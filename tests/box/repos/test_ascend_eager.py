"""Exercise the remote request lifecycle and state guards without engine imports."""

import asyncio
import importlib.util
import json
import os
import socket
import sys
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace as NS
from uuid import uuid4

import pytest

from inferrsi.box.control import Box
from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import BoxError, Command, Identity
from inferrsi.box.repos.vllm_ascend import AscendEagerLab
from inferrsi.box.repos.vllm_ascend.profile import (
    MISS_TARGET,
    MISS_WITNESS,
    RESET_ITEMS,
    RUNNER_MODULE,
    RUNNER_SOURCE,
    TARGET,
    WITNESS,
    RuntimeProfile,
    validate_worker,
)
from inferrsi.box.repos.vllm_ascend.runtime import _Frontend
from inferrsi.box.repos.vllm_ascend.worker import _WorkerService

SOURCE = """class NPUModelRunner:
    execute_model_state = None

    def sample(self, hidden_states, input_batch, grammar_output):
        return hidden_states + 42

    def pool(self):
        return 7
"""


class FakeNPU:
    index = None

    @contextmanager
    def device(self, device):
        assert self.index is None
        self.index = device.index
        try:
            yield
        finally:
            self.index = None

    def current_device(self):
        return self.index


class FakeEngine:
    def __init__(self, service):
        self.service = service
        self.calls = []
        self.paused = False
        self.clear_cache = True
        self.cache = {"initial-prefix": "live blocks"}
        self.bad_id = False
        self.pool = None

    async def collective_rpc(self, method, args, timeout):
        self.calls.append(method)
        mapping = {
            "box_eager_exchange": self.service.exchange,
            "box_eager_prepare": self.service.prepare,
            "box_eager_arm": self.service.arm,
            "box_eager_finish": self.service.finish,
        }
        return [mapping[method](*args)]

    async def add_request(self, external_id, prompt, params):
        assert not self.paused
        self.calls.append("generate")
        runner = self.service.runner
        runner.sample(999, NS(req_ids=["unrelated-request"]), None)
        internal_id = external_id + "-abcdefgh"
        first = runner.sample(3, NS(req_ids=[internal_id]), None)
        if self.pool == "same":
            runner.execute_model_state = NS(input_batch=NS(req_ids=[internal_id]))
            runner.pool()
            runner.execute_model_state = None
        elif self.pool == "unrelated":
            runner.pool()
        if self.bad_id:
            internal_id = external_id + "-abcdefgh2"

        async def get():
            await asyncio.sleep(0)
            return NS(
                request_id=external_id,
                finished=True,
                outputs=[NS(token_ids=[first], text=str(first))],
            )

        return NS(
            request_id=internal_id, get=get, close=lambda: self.calls.append("collector_close")
        )

    def get_tokenizer(self):
        self.calls.append("tokenize")
        return NS(encode=lambda prompt: [len(prompt)])

    async def pause_generation(self, *, mode, clear_cache):
        assert mode == "wait" and clear_cache is False
        self.calls.append("pause")
        self.paused = True

    async def reset_prefix_cache(self):
        assert self.paused
        self.calls.append("cache_reset")
        if self.clear_cache:
            self.cache.clear()
        return self.clear_cache

    async def resume_generation(self):
        self.calls.append("resume")
        self.paused = False


@pytest.fixture
def setup_worker(tmp_path, monkeypatch):
    path = tmp_path / RUNNER_SOURCE
    path.parent.mkdir(parents=True)
    path.write_text(SOURCE, encoding="utf-8")
    profile = RuntimeProfile("fixture", str(tmp_path), str(tmp_path), {})

    def start():
        spec = importlib.util.spec_from_file_location(RUNNER_MODULE, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, RUNNER_MODULE, module)
        spec.loader.exec_module(module)
        device = NS(type="npu", index=0)
        npu = FakeNPU()
        worker = NS(model_runner=module.NPUModelRunner(), device=device, rank=0, syncs=0)

        def synchronize():
            assert npu.current_device() == device.index
            worker.syncs += 1

        worker.synchronize_device = synchronize
        identity = Identity(uuid4().hex, "cpu-lease", "npu-0", 0, uuid4().hex)
        service = _WorkerService(
            worker,
            npu,
            module,
            profile,
            identity,
            profile.parent_source_hash(),
            lambda: None,
        )
        return worker, identity, service, FakeEngine(service)

    return start


class InProcessLab:
    reset_items = RESET_ITEMS

    def __init__(self, setup_worker):
        self.setup_worker = setup_worker
        self.cleaned = False

    def start(self, deadline):
        self.worker, identity, self.service, self.engine = self.setup_worker()
        self.frontend = _Frontend(self.engine, None)
        return identity

    def exchange(self, data, deadline, cancellation):
        return asyncio.run(self.frontend.handle(data))

    def cleanup(self, deadline):
        self.cleaned = True
        return True


def test_five_operations_use_request_scoped_worker_witness_and_reset(setup_worker):
    lab = InProcessLab(setup_worker)
    box = Box(lab)
    identity = box.identity
    source = box.source(RUNNER_MODULE)["details"]
    patch = PatchSpec(
        "change",
        RUNNER_MODULE,
        identity.instance_id,
        identity.generation,
        source["source_hash"],
        (TARGET,),
        SOURCE.replace("+ 42", "+ 43"),
        "parent",
        "candidate",
    )
    assert box.install(patch)["code"] == "ok"
    assert lab.engine.calls[-5:] == [
        "pause",
        "box_eager_prepare",
        "cache_reset",
        "box_eager_exchange",
        "resume",
    ]
    assert lab.worker.syncs == 2
    assert box.source(RUNNER_MODULE)["details"]["patch_stack"] == ["change"]
    checked = box.check("generate", {"prompt": "hello"})
    data = checked["details"]
    assert data["output"]["token_ids"] == [46]
    assert data["output"]["internal_id"] == data["witnesses"][WITNESS]["internal_id"]
    assert data["witnesses"][WITNESS]["calls"] == 1
    assert data["witnesses"][WITNESS]["device_sync_sequence"] == 3
    assert "collector_close" in lab.engine.calls
    assert box.accept_evidence(checked)
    skipped = box.check("tokenize", {"prompt": "hello"})["details"]
    assert skipped["output"]["token_ids"] == [5] and skipped["completed"]
    assert skipped["witnesses"][WITNESS]["calls"] == 0
    assert box.install(patch)["code"] == "base_mismatch"
    assert box.reset()["details"]["reset_items"] == list(RESET_ITEMS)
    assert not box.accept_evidence(checked)
    assert box.uninstall()["code"] == "ok"
    assert box.check("generate", {"prompt": "hello"})["details"]["output"]["token_ids"] == [45]
    assert box.reset("respawn")["code"] == "ok" and lab.cleaned
    assert box.identity.instance_id != identity.instance_id


def test_wrong_engine_request_and_uncleared_cache_quarantine(setup_worker):
    lab = InProcessLab(setup_worker)
    box = Box(lab)
    lab.engine.bad_id = True
    assert box.check("generate", {"prompt": "a"})["code"] == "in_doubt"
    assert lab.service.observation is None
    assert box.isolated
    assert box.reset("respawn")["code"] == "ok"
    lab.engine.clear_cache = False
    assert box.reset()["code"] == "in_doubt"
    assert lab.engine.paused
    assert lab.worker.syncs == 1


def test_effective_graph_and_parallel_profiles_fail_closed():
    worker = NS(rank=0, device=NS(type="npu"), model_runner=NS(is_pooling_model=False))
    worker.vllm_config = NS(
        parallel_config=NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
        ),
        use_v2_model_runner=True,
        speculative_config=None,
        kv_transfer_config=None,
        compilation_config=NS(mode=0, cudagraph_mode=0),
        additional_config={},
        model_config=NS(enforce_eager=True),
        cache_config=NS(enable_prefix_caching=True),
    )
    graph = {
        "none_compilation": 0,
        "none_graph": 0,
        "xlite_enabled": False,
        "npugraph_enabled": False,
    }
    validate_worker(worker, **graph)
    with pytest.raises(BoxError, match="unregistered graph"):
        validate_worker(worker, **{**graph, "xlite_enabled": True})
    with pytest.raises(BoxError, match="unregistered graph"):
        validate_worker(worker, **{**graph, "npugraph_enabled": True})
    worker.model_runner.cudagraph_manager = NS(graphs={(1, 1): True})
    with pytest.raises(BoxError, match="unregistered graph") as error:
        validate_worker(worker, **graph)
    assert error.value.code == "restart_required"
    worker.vllm_config.parallel_config.tensor_parallel_size = 2
    with pytest.raises(BoxError, match="single-NPU MRv2"):
        validate_worker(worker, **graph)


def test_real_generate_can_select_the_pooling_miss_without_hiding_a_pool_call(setup_worker):
    lab = InProcessLab(setup_worker)
    box = Box(lab)
    workload = {"prompt": "hello", "target": MISS_TARGET}
    checked = box.check("generate", workload)
    details = checked["details"]
    assert details["selected_target"] == MISS_WITNESS
    assert details["output"]["token_ids"] == [45]
    assert details["witnesses"][MISS_WITNESS]["calls"] == 0
    assert details["witnesses"][WITNESS]["calls"] == 1
    assert box.accept_evidence(checked)
    lab.engine.pool = "same"
    matched = box.check("generate", workload)
    assert matched["details"]["witnesses"][MISS_WITNESS]["calls"] == 1
    lab.engine.pool = "unrelated"
    assert box.check("generate", workload)["code"] == "in_doubt"


def test_preflight_rejections_preserve_activation_and_live_cache(setup_worker):
    lab = InProcessLab(setup_worker)
    box = Box(lab)
    identity = box.identity
    known = box.source(RUNNER_MODULE)["details"]
    observed = box.check("generate", {"prompt": "hello"})
    patch = PatchSpec(
        "old",
        RUNNER_MODULE,
        identity.instance_id,
        identity.generation,
        "0" * 64,
        (TARGET,),
        SOURCE.replace("+ 42", "+ 43"),
    )
    assert box.install(patch)["code"] == "base_mismatch"
    assert box.uninstall("unknown")["code"] == "unknown_patch"
    observation_only = PatchSpec(
        "pool",
        RUNNER_MODULE,
        identity.instance_id,
        identity.generation,
        known["source_hash"],
        (MISS_TARGET,),
        SOURCE.replace("return 7", "return 9"),
    )
    assert box.install(observation_only)["code"] == "restart_required"
    assert "cache_reset" not in lab.engine.calls
    assert lab.engine.cache == {"initial-prefix": "live blocks"}
    assert box.identity == identity and box.accept_evidence(observed)


def test_failure_after_cache_clear_quarantines_even_if_worker_reversed_swap(setup_worker):
    lab = InProcessLab(setup_worker)
    box = Box(lab)
    identity = box.identity
    base = box.source(RUNNER_MODULE)["details"]
    installed = PatchSpec(
        "fail",
        RUNNER_MODULE,
        identity.instance_id,
        identity.generation,
        base["source_hash"],
        (TARGET,),
        SOURCE.replace("+ 42", "+ 43"),
    )
    synchronize = lab.worker.synchronize_device

    def fail_after_swap():
        if lab.worker.syncs == 1 and lab.service.runner.sample(3, None, None) == 46:
            raise OSError("worker fence failure after clearing host cache")
        synchronize()

    lab.worker.synchronize_device = fail_after_swap
    result = box.install(installed)
    assert result["code"] == "in_doubt" and box.isolated and lab.engine.paused
    assert "scheduler cache clear" in result["details"]["reason"]
    assert "restored_request_state" not in result["details"] and not lab.engine.cache
    assert lab.service.runner.sample(3, None, None) == 45


@pytest.mark.skipif(
    not hasattr(socket, "AF_UNIX") or sys.platform == "win32", reason="POSIX socket"
)
def test_disconnect_quarantines_private_frontend(setup_worker):
    async def simulate(address):
        _, identity, service, engine = setup_worker()
        frontend = _Frontend(engine, None)
        entered = asyncio.Event()
        aborted = asyncio.Event()
        closed = asyncio.Event()
        internal_id = None

        async def wait_forever():
            entered.set()
            await asyncio.Event().wait()

        async def start_request(request, prompt, sampling):
            nonlocal internal_id
            internal_id = request + "-abcdefgh"
            return NS(request_id=internal_id, get=wait_forever, close=closed.set)

        async def abort(request, *, internal):
            assert internal and request == internal_id
            aborted.set()

        engine.add_request = start_request
        engine.abort = abort
        server = await asyncio.start_unix_server(frontend.connection, path=address)
        async with server:
            _, writer = await asyncio.open_unix_connection(address)
            command = Command(
                "check",
                "request",
                "tx",
                monotonic() + 5,
                identity,
                {"workload": "generate", "input": {"prompt": "a"}},
            )
            writer.write(command.wire() + b"\n")
            await writer.drain()
            await asyncio.wait_for(entered.wait(), timeout=1)
            writer.close()
            await writer.wait_closed()
            try:
                await asyncio.wait_for(aborted.wait(), timeout=1)
                await asyncio.wait_for(closed.wait(), timeout=1)
                assert frontend.isolated
                assert service.observation is not None
            finally:
                service.observation.close()

    with TemporaryDirectory(prefix="bx-") as directory:
        asyncio.run(simulate(Path(directory) / "control.sock"))


@pytest.mark.skipif(
    not hasattr(socket, "AF_UNIX") or sys.platform == "win32", reason="POSIX socket"
)
def test_lab_requires_owned_frontend_and_verified_cleanup(tmp_path, monkeypatch):
    path = tmp_path / RUNNER_SOURCE
    path.parent.mkdir(parents=True)
    path.write_text(SOURCE, encoding="utf-8")
    profile = RuntimeProfile("fixture", str(tmp_path), str(tmp_path), {})
    process = NS(pid=91, poll=lambda: None)
    monkeypatch.setattr(os, "getpgid", {91: 91, 92: 91}.__getitem__)

    @contextmanager
    def launch(argv, attempt):
        config = Path(argv[-1])
        expected = json.loads(config.read_text(encoding="utf-8"))
        worker = {
            "identity": expected["identity"],
            "source_hash": profile.parent_source_hash(),
            "versions": {},
            "rank": 0,
            "device": "npu:0",
            "pid": 92,
            "device_sync_sequence": 1,
            "worker": "NPUWorker",
            "runner": "NPUModelRunner",
        }
        ready = {"pid": process.pid, "worker": worker}
        if attempt == 1:
            ready["pid"] += 1
        owner = {"process_group_id": process.pid}
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as endpoint:
            endpoint.bind(str(config.with_name("control.sock")))
            config.with_name("ready.json").write_text(json.dumps(ready), encoding="utf-8")
            yield process, owner
        owner["domain_empty"] = attempt == 1

    lab = AscendEagerLab(profile, "owned-cpu-lease", launch)
    with pytest.raises(BoxError, match="wrong process owner"):
        Box(lab)
    assert lab.cleanup_proof["domain_empty"]

    box = Box(lab)
    assert asdict(box.identity) == lab.startup["worker"]["identity"]
    assert box.reset("respawn")["code"] == "in_doubt"
    assert lab.launches == 2
    assert not lab.cleanup_proof["domain_empty"]
