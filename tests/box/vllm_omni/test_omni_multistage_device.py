"""CPU tests for the multi-stage device path: remote stage transport, AR mount, residency."""

from __future__ import annotations

import importlib
import json
import os
import pickle
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from time import monotonic
from types import ModuleType, SimpleNamespace
from weakref import ref

import pytest

from inferrsi.box.control import Box
from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import (
    SCHEMA_VERSION,
    BoxError,
    Command,
    Identity,
    decode,
    encode,
    source_hash,
)
from inferrsi.box.repos.vllm_omni import (
    MultiStageOmniLab,
    VersionedStageConnector,
    VllmOmniConfig,
    engine_hook,
    minimax_h3_disaggregated_profile,
    stage_host,
)
from inferrsi.box.repos.vllm_omni import admission as admission_module
from inferrsi.box.repos.vllm_omni import stage_state as stage_state_module
from inferrsi.box.repos.vllm_omni.ar_stage_worker import (
    ArStageWorkerExtension,
    resolve_ar_stage_backend,
    validate_eager_ar_worker,
)
from inferrsi.box.repos.vllm_omni.config import extension_for_device_prefix
from inferrsi.box.repos.vllm_omni.stage_state import residency_fields, stage_state
from inferrsi.box.repos.vllm_omni.worker import DiffusionWorkerService, group_frame


class _FakeParameter:
    def __init__(self, pointer: int):
        self.data = self
        self.dtype = "float32"
        self._pointer = pointer

    def data_ptr(self) -> int:
        return self._pointer

    def numel(self) -> int:
        return 4


class _FakeModel:
    def __init__(self, pointer: int):
        self._pointer = pointer

    def named_parameters(self):
        return [("weight", _FakeParameter(self._pointer))]


class _Device:
    def __init__(self, text: str, index: int = 0):
        self._text = text
        self.index = index

    def __str__(self) -> str:
        return self._text


def _stage_worker(stage_id: int, rank: int = 0, pointer: int = 0x1000):
    parallel = SimpleNamespace(
        data_parallel_size=1,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        sequence_parallel_size=1,
        ulysses_degree=1,
        ring_degree=1,
        allgather_degree=1,
        cfg_parallel_size=1,
        use_hsdp=False,
    )
    od_config = SimpleNamespace(
        stage_id=stage_id,
        num_gpus=1,
        enforce_eager=True,
        diffusion_use_graph=False,
        enable_cuda_graph=False,
        step_execution=False,
        parallel_config=parallel,
    )
    pipeline = SimpleNamespace(enable_cuda_graph_decode=False, transformer=None)
    runner = SimpleNamespace(pipeline=pipeline, model=_FakeModel(pointer))
    return SimpleNamespace(
        rank=rank,
        stage_id=stage_id,
        od_config=od_config,
        device=_Device(f"npu:{stage_id}", index=stage_id),
        model_runner=runner,
        synchronize_device=lambda: None,
    )


def _stage_service(stage_id: int, pkg: str, *, preload: tuple[str, ...] = (), rank: int = 0):
    cfg = VllmOmniConfig(
        model="MiniMax-H3",
        stage_id=stage_id,
        module_prefixes=(f"{pkg}.",),
        preload_modules=preload,
    )
    backend = SimpleNamespace(
        validate_worker=lambda worker, config: None,
        device_context=lambda worker: nullcontext(),
        synchronize=lambda worker: None,
    )
    identity = Identity(
        f"inst-s{stage_id}-r{rank}", "lease-ms", f"stage{stage_id}-rank{rank}", 0, "act-0"
    )
    return DiffusionWorkerService(_stage_worker(stage_id, rank=rank), backend, cfg, identity)


# --- 1. A real residency_probe producer ------------------------------------------------


def test_residency_fields_read_the_live_model_instance_and_weight_storage(monkeypatch):
    # Reproduce model address reuse independently of the allocator.
    monkeypatch.setattr(stage_state_module, "id", lambda _: 0x1234, raising=False)
    worker = _stage_worker(0, pointer=0x1000)
    original = ref(worker.model_runner.model)
    first = residency_fields(worker)
    assert first["pid"] == os.getpid()
    assert len(first["weight_storage_id"]) == 64
    assert residency_fields(worker) == first

    worker.model_runner.model = None
    assert original() is None
    worker.model_runner.model = _FakeModel(0x1000)
    replaced = residency_fields(worker)
    assert replaced["pid"] == first["pid"]
    assert replaced["model_instance_id"] != first["model_instance_id"]
    assert replaced["weight_storage_id"] == first["weight_storage_id"]

    worker.model_runner.model._pointer = 0x2000
    reloaded = residency_fields(worker)
    assert reloaded["model_instance_id"] == replaced["model_instance_id"]
    assert reloaded["weight_storage_id"] != replaced["weight_storage_id"]


def test_residency_fields_fail_closed_without_a_weight_holder():
    worker = _stage_worker(0)
    worker.model_runner.model = None
    with pytest.raises(BoxError) as exc:
        residency_fields(worker)
    assert exc.value.code == "restart_required"


def test_stage_state_reports_module_proofs_and_transaction_state(tmp_path, monkeypatch):
    pkg = "omni_stage_state_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "dit.py").write_text("def denoise_step(x):\n    return x * 2\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    importlib.import_module(pkg)
    importlib.import_module(f"{pkg}.dit")
    try:
        service = _stage_service(1, pkg, preload=(f"{pkg}.dit",))
        state = stage_state(service)
        assert state["stage_id"] == 1
        assert state["role"] == "worker"
        assert state["prepared"] is None
        assert state["pending_reversal"] is None
        assert state["residency"]["pid"] == os.getpid()
        proof = state["modules"][f"{pkg}.dit"]
        assert proof["source_hash"] == source_hash(proof["source"])
        assert len(proof["structure_hash"]) == 64
        assert "denoise_step" in proof["bindings"]
        assert state["module"] is None

        inspected = stage_state(service, f"{pkg}.dit")
        assert inspected["module"]["module"] == f"{pkg}.dit"
    finally:
        for name in (pkg, f"{pkg}.dit"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


# --- 2. VersionedStageConnector on a real connector transport ---------------------------


class _RecordingTransport:
    """A connector transport with the real ``put`` / ``get`` / ``cleanup`` surface."""

    def __init__(self):
        self.published: dict[str, object] = {}
        self.gets: list[str] = []
        self.cleaned: list[str] = []

    def put(self, src_stage_id, dst_stage_id, key, data):
        self.published[key] = data
        return {"ok": True, "size": 1, "metadata": {"shm": {"name": key}}}

    def get(self, src_stage_id, dst_stage_id, key):
        self.gets.append(key)
        if key not in self.published:
            return None
        return {"data": self.published.pop(key), "size": 1}

    def cleanup(self, key):
        self.cleaned.append(key)
        return self.published.pop(key, None) is not None


def test_delayed_cross_generation_chunk_is_rejected_before_the_real_connector_is_read():
    transport = _RecordingTransport()
    conn = VersionedStageConnector(
        "shm_stage0_to_stage1",
        src_stage_id=0,
        dst_stage_id=1,
        generation=0,
        transport=transport,
    )
    stale = conn.send({"chunk": "old"})
    assert transport.published[stale.transfer_id] == {"chunk": "old"}

    fresh = conn.send({"chunk": "new"})
    assert conn.receive(fresh) == {"chunk": "new"}
    assert transport.gets == [fresh.transfer_id]

    pending = conn.send({"chunk": "pending"})
    proof = conn.reset(1)
    # Both the delivered-generation leftovers are released through the real connector.
    assert proof["dropped_chunks"] == 2
    assert proof["generation"] == 1
    assert transport.cleaned == [stale.transfer_id, pending.transfer_id]

    with pytest.raises(BoxError) as exc:
        conn.receive(stale)
    assert exc.value.code == "in_doubt"
    assert "stale_generation" in str(exc.value)
    # The guard runs before the real connector is touched.
    assert stale.transfer_id not in transport.gets


def test_connector_without_a_transport_keeps_the_in_process_contract():
    conn = VersionedStageConnector("shm_stage0_to_stage1", src_stage_id=0, dst_stage_id=1)
    chunk = conn.send({"chunk": 1})
    assert conn.receive(chunk) == {"chunk": 1}


# --- 3. The stage host control envelopes ------------------------------------------------


class _StubParticipants:
    stage_id = 1
    boot = {0: {"pid": 1}}

    def rank_frame(self, rank, action, command, *args, valid_identities):
        return {
            "rank": rank,
            "phase": action,
            "result": {"authorized": command.transaction_id, "receipt": encode({"a": 1})},
        }

    def rank_state(self, rank, module, deadline):
        return {"pid": os.getpid(), "rank": rank, "stage_id": 1, "role": "worker", "modules": {}}

    def rank_connector(self, rank, connector_id, action, request, deadline):
        return {"ok": True, "size": 1, "metadata": None}


class _IdleEngine:
    """A stage engine whose scheduler proves it holds no queued work."""

    def __init__(self, *, queued: bool = False):
        self.scheduler = SimpleNamespace(has_requests=lambda: queued)


def test_stage_host_control_envelopes_round_trip_encoded_receipts(tmp_path):
    host = stage_host.StageBoxHost(
        _IdleEngine(), {"identity": {}, "config": {}}, stage_id=1, directory=tmp_path
    )
    host.participants = _StubParticipants()
    command = Command(
        "install", "op-1", "tx-1", monotonic() + 30.0, Identity("i", "l", "p", 0, "a"), {}
    )

    rpc = encode(
        {
            "schema_version": SCHEMA_VERSION,
            "box_stage_rpc": {
                "rank": 0,
                "action": "prepare",
                "command": {**asdict(command), "schema_version": SCHEMA_VERSION},
                "args": [],
            },
        }
    )
    reply = decode(host._control(rpc))
    assert reply["box_stage_reply"]["result"]["authorized"] == "tx-1"
    # Encoded receipts survive the JSON channel as bytes.
    assert stage_host.unwire(reply["box_stage_reply"]["result"]["receipt"]) == encode({"a": 1})

    state = decode(
        host._control(
            encode(
                {
                    "schema_version": SCHEMA_VERSION,
                    "box_stage_state": {"rank": 0, "module": None, "deadline": monotonic() + 30.0},
                }
            )
        )
    )
    assert state["box_stage_reply"]["stage_id"] == 1
    assert state["box_stage_reply"]["in_flight"] == 0

    connector = decode(
        host._control(
            encode(
                {
                    "schema_version": SCHEMA_VERSION,
                    "box_stage_connector": {
                        "rank": 0,
                        "connector_id": "shm_stage0_to_stage1",
                        "action": "put",
                        "request": {"from_stage": "0", "to_stage": "1", "key": "k", "data": 1},
                        "deadline": monotonic() + 30.0,
                    },
                }
            )
        )
    )
    assert connector["box_stage_reply"]["ok"] is True

    with pytest.raises(BoxError) as exc:
        host._control(encode({"schema_version": SCHEMA_VERSION, "unknown": {}}))
    assert exc.value.code == "invalid_request"


def test_stage_host_serves_one_socket_ready_file_and_gate_per_stage(tmp_path):
    first = stage_host.StageBoxHost(object(), {}, stage_id=0, directory=tmp_path)
    second = stage_host.StageBoxHost(object(), {}, stage_id=1, directory=tmp_path)
    assert first.socket != second.socket
    assert first.ready_name == "ready-stage0.json"
    assert second.ready_name == "ready-stage1.json"
    assert first.gate_directory != second.gate_directory


# --- 4. The stage 0 ar_encoder Box mount point ------------------------------------------


def test_engine_hook_mounts_the_ar_stage_engine_core(tmp_path, monkeypatch):
    recorded: dict = {}

    class _Host:
        def __init__(self, engine, raw, *, stage_id, directory, rank_rpc=None):
            recorded.update(
                engine=engine, raw=raw, stage_id=stage_id, directory=directory, rank_rpc=rank_rpc
            )

        def start(self):
            recorded["started"] = True

        def stop(self):
            recorded["stopped"] = True

    monkeypatch.setattr(stage_host, "StageBoxHost", _Host)
    monkeypatch.setattr(engine_hook, "_AR_STAGE_ID", None)

    module = ModuleType("vllm_omni.engine.stage_engine_core_proc")
    seen: dict = {}

    class StageEngineCoreProc:
        def __init__(self, vllm_config):
            seen["vllm_config"] = vllm_config
            self.model_executor = SimpleNamespace(collective_rpc=lambda *a, **k: [])

        @staticmethod
        def run_stage_core(*args, **kwargs):
            seen["run_kwargs"] = kwargs

    module.StageEngineCoreProc = StageEngineCoreProc
    for name in ("vllm_omni", "vllm_omni.engine"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm_omni.engine.stage_engine_core_proc", module)

    ar_config = VllmOmniConfig(model="MiniMax-H3", stage_id=0, stage_kind="ar_encoder")
    dit_config = VllmOmniConfig(model="MiniMax-H3", stage_id=1)
    launch = tmp_path / "launch.json"
    launch.write_text(
        json.dumps(
            {
                "identity": asdict(Identity("i", "l", "p", 0, "a")),
                "config": dit_config.to_dict(),
                "stage_configs": {"0": ar_config.to_dict(), "1": dit_config.to_dict()},
                "device_prefix": "npu",
                "deadline": monotonic() + 30.0,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(engine_hook.SOCKET_ENV, str(tmp_path / "control.sock"))
    engine_hook.install()

    assert engine_hook.stage_config(json.loads(launch.read_text(encoding="utf-8")), 0) == (
        ar_config.to_dict()
    )

    # The manager hands this to multiprocessing as a spawn target, which dumps
    # the target function itself: only a module-level function pickles.
    assert (
        pickle.loads(pickle.dumps(StageEngineCoreProc.run_stage_core))
        is engine_hook._run_stage_core
    )
    StageEngineCoreProc.run_stage_core(omni_stage_id=0)
    assert seen["run_kwargs"] == {"omni_stage_id": 0}

    vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(worker_extension_cls=""))
    engine = StageEngineCoreProc(vllm_config=vllm_config)
    assert recorded["stage_id"] == 0
    assert recorded["started"] is True
    assert recorded["raw"]["config"] == ar_config.to_dict()
    assert vllm_config.parallel_config.worker_extension_cls.endswith(
        "AscendArStageWorkerExtension"
    )
    assert engine is recorded["engine"]


def test_engine_hook_leaves_a_single_stage_launch_on_the_diffusion_mount(tmp_path, monkeypatch):
    launch = tmp_path / "launch.json"
    launch.write_text(
        json.dumps(
            {
                "identity": asdict(Identity("i", "l", "p", 0, "a")),
                "config": VllmOmniConfig(model="MiniMax-H3").to_dict(),
                "device_prefix": "npu",
                "deadline": monotonic() + 30.0,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(engine_hook.SOCKET_ENV, str(tmp_path / "control.sock"))
    before = [type(f).__name__ for f in sys.meta_path]
    engine_hook.install()
    mounted = {
        finder.fullname
        for finder in sys.meta_path
        if isinstance(finder, engine_hook._AfterImport)
    }
    assert "vllm_omni.diffusion.diffusion_engine" in mounted
    assert "vllm_omni.engine.stage_engine_core_proc" not in mounted
    assert engine_hook.stage_config(json.loads(launch.read_text(encoding="utf-8")), 0) is None
    assert before is not None


# --- 5. The AR stage worker -------------------------------------------------------------


def test_ar_stage_extension_is_resolved_per_stage_kind():
    assert extension_for_device_prefix("npu") == (
        "inferrsi.box.repos.vllm_omni.worker.AscendDiffusionWorkerExtension"
    )
    assert extension_for_device_prefix("npu", stage_kind="ar_encoder").endswith(
        "AscendArStageWorkerExtension"
    )
    assert extension_for_device_prefix("cuda", stage_kind="ar_encoder").endswith(
        "CudaArStageWorkerExtension"
    )
    assert resolve_ar_stage_backend("npu").device_prefix == "npu"
    with pytest.raises(BoxError) as exc:
        resolve_ar_stage_backend("tpu")
    assert exc.value.code == "restart_required"


def test_ar_stage_worker_validation_refuses_a_non_eager_or_wrong_stage_rank():
    worker = SimpleNamespace(
        stage_id=0,
        rank=0,
        device=_Device("npu:0"),
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(enforce_eager=True)),
        model_runner=SimpleNamespace(),
    )
    validate_eager_ar_worker(
        worker, expected_stage_id=0, expected_num_gpus=1, expected_device_prefix="npu"
    )

    worker.vllm_config.model_config.enforce_eager = False
    with pytest.raises(BoxError) as eager_exc:
        validate_eager_ar_worker(
            worker, expected_stage_id=0, expected_num_gpus=1, expected_device_prefix="npu"
        )
    assert eager_exc.value.code == "restart_required"

    # vLLM stores the flag on ModelConfig only; a config object without it is
    # not proof of an eager worker.
    worker.vllm_config = SimpleNamespace(enforce_eager=True)
    with pytest.raises(BoxError) as level_exc:
        validate_eager_ar_worker(
            worker, expected_stage_id=0, expected_num_gpus=1, expected_device_prefix="npu"
        )
    assert level_exc.value.code == "restart_required"

    worker.vllm_config = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=True))
    worker.stage_id = 1
    with pytest.raises(BoxError) as stage_exc:
        validate_eager_ar_worker(
            worker, expected_stage_id=0, expected_num_gpus=1, expected_device_prefix="npu"
        )
    assert stage_exc.value.code == "restart_required"

    worker.stage_id = 0
    worker.rank = 3
    with pytest.raises(BoxError) as rank_exc:
        validate_eager_ar_worker(
            worker, expected_stage_id=0, expected_num_gpus=1, expected_device_prefix="npu"
        )
    assert rank_exc.value.code == "restart_required"


def test_ar_stage_extension_answers_only_the_addressed_rank():
    worker = ArStageWorkerExtension()
    worker.rank = 1
    assert worker.box_boot(0, {}, {}) is None
    assert worker.box_group_rpc(0, "prepare", b"") is None
    assert worker.box_stage_state(0) is None
    assert worker.box_stage_connector(0, "shm_stage0_to_stage1", "put", {}) is None


def test_stage_executor_rank_rpc_passes_the_addressed_rank_to_every_worker():
    calls = []

    class _Executor:
        def collective_rpc(self, method, timeout=None, args=()):
            calls.append((method, args))
            return [None, {"rank": 1}]

    rpc = stage_host.executor_rank_rpc(SimpleNamespace(model_executor=_Executor()))
    assert rpc(1, "box_boot", ("identity", "config"), monotonic() + 30.0) == {"rank": 1}
    assert calls == [("box_boot", (1, "identity", "config"))]

    with pytest.raises(BoxError) as exc:
        rpc(2, "box_boot", (), monotonic() + 30.0)
    assert exc.value.code == "in_doubt"


# --- 6. The multi-stage Lab drives the coordinator over remote stage services -----------


class _InProcessChannel:
    """Route one stage's control envelopes to in-process worker services."""

    def __init__(self, services):
        self.services = services

    def group_rpc(self, rank, action, command, args=()):
        frame = group_frame(self.services[rank], action, command.wire(), *args)
        if frame.get("error") is not None and not (
            action == "commit" and frame["error"] in {"worker_error", "rebuild_failed"}
        ):
            raise BoxError("in_doubt", "stage participant did not settle its RPC")
        return frame

    def state(self, rank, module, deadline):
        state = stage_state(self.services[rank], module)
        state["in_flight"] = 0
        return state

    def connector(self, rank, connector_id, action, request, deadline):
        raise BoxError("restart_required", "no real connector is bound in this CPU test")


class _InProcessMultiStageLab(MultiStageOmniLab):
    """Replace only the process launch; transport and coordinator stay production code."""

    def __init__(self, *args, readiness, **kwargs):
        super().__init__(*args, **kwargs)
        self._readiness = readiness

    def start(self, deadline):
        expected = Identity("inst-ms", "lease-ms", "multistage", 0, "act-0")
        self._socket = Path(self._directory_hint) / "control.sock"
        self._build_coordinator(expected, self._readiness, deadline)
        return expected

    def cleanup(self, deadline):
        return True

    def isolate(self):
        return None


@contextmanager
def _no_drain_gate():
    yield


def _build_lab(tmp_path, services_by_stage, *, channel_factory=None):
    profile = minimax_h3_disaggregated_profile()
    stage_configs = {
        stage_id: VllmOmniConfig(
            model="MiniMax-H3",
            stage_id=stage_id,
            stage_kind=profile.stage_by_address(stage_id, role).model_role,
        )
        for stage_id, role in ((0, "ar_encoder"), (1, "dit_diffusion"))
    }
    readiness = {
        stage_id: {
            "pid": os.getpid(),
            "stage_id": stage_id,
            "worker": {"rank": 0, "identity": asdict(service.endpoint.identity)},
            "workers": [{"rank": 0, "identity": asdict(service.endpoint.identity)}],
        }
        for stage_id, service in services_by_stage.items()
    }
    if channel_factory is None:

        def channel_factory(path, stage_id):
            return _InProcessChannel([services_by_stage[stage_id]])

    lab = _InProcessMultiStageLab(
        stage_configs,
        "lease-ms",
        lambda argv, count: None,
        profile=profile,
        channel_factory=channel_factory,
        readiness=readiness,
    )
    lab._directory_hint = str(tmp_path)
    return lab


def test_multistage_lab_drives_box_install_uninstall_over_remote_stage_services(
    tmp_path, monkeypatch
):
    pkg = "omni_multistage_lab_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    base_dit = "def denoise_step(x):\n    return x * 2\n"
    cand_dit = "def denoise_step(x):\n    return x * 3\n"
    (pkg_dir / "dit.py").write_text(base_dit, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    importlib.import_module(pkg)
    dit_mod = importlib.import_module(f"{pkg}.dit")
    monkeypatch.setattr(
        admission_module.Admission, "drain", lambda self, deadline: _no_drain_gate()
    )

    try:
        services = {
            0: _stage_service(0, pkg),
            1: _stage_service(1, pkg, preload=(f"{pkg}.dit",)),
        }
        lab = _build_lab(tmp_path, services)
        box = Box(lab, timeout=30.0)

        src = box.source(f"{pkg}.dit", stage_id=1, model_role="dit_diffusion")
        assert src["code"] == "ok"
        assert src["details"]["module"] == f"stage1:dit_diffusion:worker:{pkg}.dit"
        assert src["details"]["source_hash"] == source_hash(base_dit)

        identity = box.identity
        install = box.install(
            PatchSpec(
                patch_id="p-dit",
                module=f"{pkg}.dit",
                instance_id=identity.instance_id,
                generation=identity.generation,
                base_hash=source_hash(base_dit),
                targets=("denoise_step",),
                source=cand_dit,
                stage_id=1,
                model_role="dit_diffusion",
            )
        )
        assert install["code"] == "ok", install
        assert dit_mod.denoise_step(3) == 9
        assert install["details"]["stages"] == [[1, "dit_diffusion"]]
        # Residency of the untouched stage is proven from its own live objects.
        participants = {
            (p["stage_id"], p["model_role"], p["rank"]): p
            for p in install["details"]["residency"]["participants"]
        }
        assert (0, "ar_encoder", 0) in participants
        assert participants[(0, "ar_encoder", 0)]["pid"] == os.getpid()

        uninstall = box.uninstall()
        assert uninstall["code"] == "ok", uninstall
        assert uninstall["details"]["removed_patch_ids"] == ["p-dit"]
        assert dit_mod.denoise_step(3) == 6
        box.close()
    finally:
        for name in (pkg, f"{pkg}.dit"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_multistage_lab_refuses_an_unaddressed_source(tmp_path, monkeypatch):
    pkg = "omni_multistage_lab_unaddressed_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "dit.py").write_text("def denoise_step(x):\n    return x * 2\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    importlib.import_module(pkg)
    importlib.import_module(f"{pkg}.dit")
    monkeypatch.setattr(
        admission_module.Admission, "drain", lambda self, deadline: _no_drain_gate()
    )
    try:
        lab = _build_lab(
            tmp_path,
            {
                0: _stage_service(0, pkg),
                1: _stage_service(1, pkg, preload=(f"{pkg}.dit",)),
            },
        )
        box = Box(lab, timeout=30.0)
        reply = box.source(f"{pkg}.dit")
        assert reply["code"] == "invalid_request"
        box.close()
    finally:
        for name in (pkg, f"{pkg}.dit"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


# --- 7. One check arms every enrolled participant with its own stage's targets --


def _enrolled_stage_service(stage_id, pkg, module, target, *, rank=0):
    cfg = VllmOmniConfig(
        model="MiniMax-H3",
        stage_id=stage_id,
        module_prefixes=(f"{pkg}.",),
        allowed_modules=(module,),
        allowed_targets=(f"{module}:{target}",),
        preload_modules=(module,),
    )
    backend = SimpleNamespace(
        validate_worker=lambda worker, config: None,
        device_context=lambda worker: nullcontext(),
        synchronize=lambda worker: None,
    )
    identity = Identity(
        f"inst-s{stage_id}-r{rank}", "lease-ms", f"stage{stage_id}-rank{rank}", 0, "act-0"
    )
    return DiffusionWorkerService(_stage_worker(stage_id, rank=rank), backend, cfg, identity)


class _RecordingChannel(_InProcessChannel):
    """Record the group RPCs one stage was asked for, then run them for real."""

    def __init__(self, services, stage_id, calls):
        super().__init__(services)
        self.stage_id = stage_id
        self.calls = calls

    def group_rpc(self, rank, action, command, args=()):
        self.calls.append((self.stage_id, rank, action, command))
        return super().group_rpc(rank, action, command, args)


def _video_output(external_id):
    return {
        "external_id": external_id,
        "status": 200,
        "request_id": "video_sync-0123456789abcdef",
        "content_type": "video/mp4",
        "bytes_len": 16,
        "sha256": "a" * 64,
        "artifact_path": "/tmp/unused.mp4",
        "inference_time_s": 1.0,
    }


def test_multistage_check_arms_each_participant_with_its_own_stage_targets(tmp_path, monkeypatch):
    pkg = "omni_multistage_check_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "ar.py").write_text("def encode_step(x):\n    return x + 1\n", encoding="utf-8")
    (pkg_dir / "dit.py").write_text("def denoise_step(x):\n    return x * 2\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    importlib.import_module(pkg)
    importlib.import_module(f"{pkg}.ar")
    importlib.import_module(f"{pkg}.dit")
    monkeypatch.setattr(
        admission_module.Admission, "drain", lambda self, deadline: _no_drain_gate()
    )

    ar_module, ar_func = f"{pkg}.ar", "encode_step"
    dit_module, dit_func = f"{pkg}.dit", "denoise_step"
    try:
        services = {
            0: _enrolled_stage_service(0, pkg, ar_module, ar_func),
            1: _enrolled_stage_service(1, pkg, dit_module, dit_func),
        }
        calls: list = []
        profile = minimax_h3_disaggregated_profile()
        stage_configs = {
            0: VllmOmniConfig(
                model="MiniMax-H3",
                stage_id=0,
                stage_kind="ar_encoder",
                module_prefixes=(f"{pkg}.",),
                allowed_modules=(ar_module,),
                allowed_targets=(f"{ar_module}:{ar_func}",),
            ),
            1: VllmOmniConfig(
                model="MiniMax-H3",
                stage_id=1,
                stage_kind="dit_diffusion",
                module_prefixes=(f"{pkg}.",),
                allowed_modules=(dit_module,),
                allowed_targets=(f"{dit_module}:{dit_func}",),
            ),
        }
        readiness = {
            stage_id: {
                "pid": os.getpid(),
                "stage_id": stage_id,
                "worker": {"rank": 0, "identity": asdict(service.endpoint.identity)},
                "workers": [{"rank": 0, "identity": asdict(service.endpoint.identity)}],
            }
            for stage_id, service in services.items()
        }
        lab = _InProcessMultiStageLab(
            stage_configs,
            "lease-ms",
            lambda argv, count: None,
            profile=profile,
            channel_factory=lambda path, stage_id: _RecordingChannel(
                [services[stage_id]], stage_id, calls
            ),
            readiness=readiness,
        )
        lab._directory_hint = str(tmp_path)
        lab._workload = lambda command, armed, cancellation: _video_output(armed["external_id"])
        box = Box(lab, timeout=30.0)

        assert box.source(ar_module, stage_id=0, model_role="ar_encoder")["code"] == "ok"
        assert box.source(dit_module, stage_id=1, model_role="dit_diffusion")["code"] == "ok"

        reply = box.check(
            "video_sync",
            {
                "prompt": "frozen",
                "observe_targets": [f"{dit_module}:{dit_func}"],
                "witness_policy": "all_ranks",
            },
        )
        assert reply["code"] == "ok", reply
        witnesses = reply["details"]["witnesses"]
        # The proof rule requires a witness for every known module, so both stages must appear.
        assert f"stage0:ar_encoder:worker:{ar_module}:{ar_func}" in witnesses
        assert f"stage1:dit_diffusion:worker:{dit_module}:{dit_func}" in witnesses
        assert set(reply["details"]["stage_witnesses"]) == {"stage0/rank0", "stage1/rank0"}

        armed = {
            stage_id: command.payload["input"]["observe_targets"]
            for stage_id, _rank, action, command in calls
            if action == "arm"
        }
        # Each participant is armed with its own stage's targets only.
        assert armed == {0: [], 1: [f"{dit_module}:{dit_func}"]}

        refused = box.check(
            "video_sync",
            {
                "prompt": "frozen",
                "observe_targets": [f"{pkg}.ghost:missing"],
                "witness_policy": "all_ranks",
            },
        )
        assert refused["code"] == "invalid_request"
        box.close()
    finally:
        for name in (pkg, f"{pkg}.ar", f"{pkg}.dit"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_multistage_check_arms_each_stage_with_its_own_target_when_both_are_requested(
    tmp_path, monkeypatch
):
    """The pilot requests both enrolled targets; each stage must arm only its own."""
    pkg = "omni_multistage_both_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "ar.py").write_text("def encode_step(x):\n    return x + 1\n", encoding="utf-8")
    (pkg_dir / "dit.py").write_text("def denoise_step(x):\n    return x * 2\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    importlib.import_module(pkg)
    importlib.import_module(f"{pkg}.ar")
    importlib.import_module(f"{pkg}.dit")
    monkeypatch.setattr(
        admission_module.Admission, "drain", lambda self, deadline: _no_drain_gate()
    )

    ar_module, ar_func = f"{pkg}.ar", "encode_step"
    dit_module, dit_func = f"{pkg}.dit", "denoise_step"
    try:
        services = {
            0: _enrolled_stage_service(0, pkg, ar_module, ar_func),
            1: _enrolled_stage_service(1, pkg, dit_module, dit_func),
        }
        calls: list = []
        stage_configs = {
            0: VllmOmniConfig(
                model="MiniMax-H3",
                stage_id=0,
                stage_kind="ar_encoder",
                module_prefixes=(f"{pkg}.",),
                allowed_modules=(ar_module,),
                allowed_targets=(f"{ar_module}:{ar_func}",),
            ),
            1: VllmOmniConfig(
                model="MiniMax-H3",
                stage_id=1,
                stage_kind="dit_diffusion",
                module_prefixes=(f"{pkg}.",),
                allowed_modules=(dit_module,),
                allowed_targets=(f"{dit_module}:{dit_func}",),
            ),
        }
        readiness = {
            stage_id: {
                "pid": os.getpid(),
                "stage_id": stage_id,
                "worker": {"rank": 0, "identity": asdict(service.endpoint.identity)},
                "workers": [{"rank": 0, "identity": asdict(service.endpoint.identity)}],
            }
            for stage_id, service in services.items()
        }
        lab = _InProcessMultiStageLab(
            stage_configs,
            "lease-ms",
            lambda argv, count: None,
            profile=minimax_h3_disaggregated_profile(),
            channel_factory=lambda path, stage_id: _RecordingChannel(
                [services[stage_id]], stage_id, calls
            ),
            readiness=readiness,
        )
        lab._directory_hint = str(tmp_path)
        lab._workload = lambda command, armed, cancellation: _video_output(armed["external_id"])
        box = Box(lab, timeout=30.0)
        assert box.source(ar_module, stage_id=0, model_role="ar_encoder")["code"] == "ok"
        assert box.source(dit_module, stage_id=1, model_role="dit_diffusion")["code"] == "ok"

        reply = box.check(
            "video_sync",
            {
                "prompt": "frozen",
                "observe_targets": [f"{ar_module}:{ar_func}", f"{dit_module}:{dit_func}"],
                "witness_policy": "all_ranks",
            },
        )
        assert reply["code"] == "ok", reply
        armed = {
            stage_id: command.payload["input"]["observe_targets"]
            for stage_id, _rank, action, command in calls
            if action == "arm"
        }
        assert armed == {
            0: [f"{ar_module}:{ar_func}"],
            1: [f"{dit_module}:{dit_func}"],
        }
        box.close()
    finally:
        for name in (pkg, f"{pkg}.ar", f"{pkg}.dit"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


# --- 8. The frontend admission mode survives a mutation and a failed arming ----------


@contextmanager
def _closing_drain(gate):
    """Mirror Admission.drain's mode switch without the POSIX lease lock."""
    gate.set_mode(b"closed")
    yield


def _stage_pkg(tmp_path, pkg, monkeypatch):
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "dit.py").write_text("def denoise_step(x):\n    return x * 2\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    importlib.import_module(pkg)
    importlib.import_module(f"{pkg}.dit")
    return pkg


def test_multistage_mutation_leaves_the_admission_gate_open(tmp_path, monkeypatch):
    pkg = _stage_pkg(tmp_path, "omni_multistage_gate_pkg", monkeypatch)
    base_dit = "def denoise_step(x):\n    return x * 2\n"
    cand_dit = "def denoise_step(x):\n    return x * 3\n"
    monkeypatch.setattr(
        admission_module.Admission, "drain", lambda self, deadline: _closing_drain(self)
    )
    try:
        services = {
            0: _stage_service(0, pkg),
            1: _stage_service(1, pkg, preload=(f"{pkg}.dit",)),
        }
        lab = _build_lab(tmp_path, services)
        admission_module.Admission(tmp_path).initialize()
        box = Box(lab, timeout=30.0)
        identity = box.identity
        install = box.install(
            PatchSpec(
                patch_id="p-gate",
                module=f"{pkg}.dit",
                instance_id=identity.instance_id,
                generation=identity.generation,
                base_hash=source_hash(base_dit),
                targets=("denoise_step",),
                source=cand_dit,
                stage_id=1,
                model_role="dit_diffusion",
            )
        )
        assert install["code"] == "ok", install
        # The drain closed admission for the mutation; nothing else reopens it.
        assert (tmp_path / "gate.mode").read_bytes() == b"open"
        box.close()
    finally:
        for name in (pkg, f"{pkg}.dit"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


class _UnsettledArmChannel(_InProcessChannel):
    """A stage channel whose arming RPC does not settle."""

    def group_rpc(self, rank, action, command, args=()):
        if action == "arm":
            raise BoxError("in_doubt", "stage participant did not settle its arming RPC")
        return super().group_rpc(rank, action, command, args)


def test_multistage_check_isolates_the_gate_when_arming_does_not_settle(tmp_path, monkeypatch):
    pkg = _stage_pkg(tmp_path, "omni_multistage_arming_pkg", monkeypatch)
    monkeypatch.setattr(
        admission_module.Admission, "drain", lambda self, deadline: _closing_drain(self)
    )
    try:
        services = {
            0: _stage_service(0, pkg),
            1: _stage_service(1, pkg, preload=(f"{pkg}.dit",)),
        }
        lab = _build_lab(
            tmp_path,
            services,
            channel_factory=lambda path, stage_id: _UnsettledArmChannel([services[stage_id]]),
        )
        admission_module.Admission(tmp_path).initialize()
        lab.start(monotonic() + 30.0)
        command = Command(
            "check",
            "op-arm",
            "tx-arm",
            monotonic() + 30.0,
            Identity("inst-ms", "lease-ms", "multistage", 0, "act-0"),
            {
                "workload": "video_sync",
                "input": {
                    "prompt": "frozen",
                    "observe_targets": [],
                    "witness_policy": "any_rank",
                },
            },
        )
        with pytest.raises(BoxError):
            lab.exchange(command.wire(), command.deadline, None)
        # The drain closed admission and no window replaced it, so the gate must
        # not be left neither open nor explicitly isolated.
        assert (tmp_path / "gate.isolated").exists()
    finally:
        for name in (pkg, f"{pkg}.dit"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_multistage_check_refuses_a_target_no_enrolled_stage_owns_before_arming(
    tmp_path, monkeypatch
):
    """A stage that owns the module but not the target must refuse, not arm."""
    pkg = "omni_multistage_target_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "ar.py").write_text("def encode_step(x):\n    return x + 1\n", encoding="utf-8")
    (pkg_dir / "dit.py").write_text("def denoise_step(x):\n    return x * 2\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    importlib.import_module(pkg)
    importlib.import_module(f"{pkg}.ar")
    importlib.import_module(f"{pkg}.dit")
    monkeypatch.setattr(
        admission_module.Admission, "drain", lambda self, deadline: _no_drain_gate()
    )

    ar_module, ar_func = f"{pkg}.ar", "encode_step"
    dit_module, dit_func = f"{pkg}.dit", "denoise_step"
    try:
        services = {
            0: _enrolled_stage_service(0, pkg, ar_module, ar_func),
            1: _enrolled_stage_service(1, pkg, dit_module, dit_func),
        }
        calls: list = []
        stage_configs = {
            0: VllmOmniConfig(
                model="MiniMax-H3",
                stage_id=0,
                stage_kind="ar_encoder",
                module_prefixes=(f"{pkg}.",),
                allowed_modules=(ar_module,),
                # This stage owns the module but admits another target.
                allowed_targets=(f"{ar_module}:other_target",),
            ),
            1: VllmOmniConfig(
                model="MiniMax-H3",
                stage_id=1,
                module_prefixes=(f"{pkg}.",),
                allowed_modules=(dit_module,),
                allowed_targets=(f"{dit_module}:{dit_func}",),
            ),
        }
        readiness = {
            stage_id: {
                "pid": os.getpid(),
                "stage_id": stage_id,
                "worker": {"rank": 0, "identity": asdict(service.endpoint.identity)},
                "workers": [{"rank": 0, "identity": asdict(service.endpoint.identity)}],
            }
            for stage_id, service in services.items()
        }
        lab = _InProcessMultiStageLab(
            stage_configs,
            "lease-ms",
            lambda argv, count: None,
            profile=minimax_h3_disaggregated_profile(),
            channel_factory=lambda path, stage_id: _RecordingChannel(
                [services[stage_id]], stage_id, calls
            ),
            readiness=readiness,
        )
        lab._directory_hint = str(tmp_path)
        lab._workload = lambda command, armed, cancellation: _video_output(armed["external_id"])
        box = Box(lab, timeout=30.0)

        reply = box.check(
            "video_sync",
            {
                "prompt": "frozen",
                "observe_targets": [f"{ar_module}:{ar_func}"],
                "witness_policy": "all_ranks",
            },
        )
        assert reply["code"] == "invalid_request", reply
        # Nothing was armed, so no rank was asked to witness a target it rejects.
        assert [call for call in calls if call[2] == "arm"] == []
        box.close()
    finally:
        for name in (pkg, f"{pkg}.ar", f"{pkg}.dit"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_stage_host_refuses_to_report_idle_without_a_scheduler_api(tmp_path):
    """A stage that cannot prove it is idle must not prove "no queued work"."""
    host = stage_host.StageBoxHost(
        object(), {"identity": {}, "config": {}}, stage_id=1, directory=tmp_path
    )
    host.participants = _StubParticipants()
    with pytest.raises(BoxError) as exc:
        host._state({"rank": 0, "module": None, "deadline": monotonic() + 30.0})
    assert exc.value.code == "restart_required"


@pytest.mark.skipif(os.name == "nt", reason="the private-directory check needs POSIX uid and mode")
def test_stage_host_start_reports_a_relaunch_into_the_same_directory_as_restart_required(
    tmp_path, monkeypatch
):
    """A relaunch into the same gate directory is recoverable, not an engine crash."""
    tmp_path.chmod(0o700)
    (tmp_path / "stage1").mkdir(mode=0o700)
    host = stage_host.StageBoxHost(
        _IdleEngine(),
        {"identity": asdict(Identity("i", "l", "p", 0, "a")), "config": {}},
        stage_id=1,
        directory=tmp_path,
    )
    monkeypatch.setattr(
        stage_host, "DiffusionParticipants", lambda *args, **kwargs: _StubParticipants()
    )
    with pytest.raises(BoxError) as exc:
        host.start()
    assert exc.value.code == "restart_required"
    ready = json.loads((tmp_path / "ready-stage1.json").read_text(encoding="utf-8"))
    assert ready["error"]["code"] == "restart_required"
