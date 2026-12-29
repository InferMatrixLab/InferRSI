"""Exercise the existing eager frontend through an enrolled bridge without an NPU."""

import asyncio
import os
import sys
from contextvars import Context
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4

import pytest
from ascend_eager_harness_protocol import RUNNER_MODULE, RUNNER_SOURCE

from inferrsi.box.control import Box
from inferrsi.box.patch import CompoundPatchSpec, PatchSpec
from inferrsi.box.protocol import (
    BoxError,
    Command,
    Identity,
    decode,
    encode,
    receipt,
    runtime_manifest_digest,
    source_hash,
)
from inferrsi.box.repos.vllm_ascend import serving
from inferrsi.box.repos.vllm_ascend.backend import AscendDeviceBackend
from inferrsi.box.repos.vllm_ascend.config import VllmAscendConfig
from inferrsi.box.repos.vllm_ascend.worker import AscendWorkerExtension
from inferrsi.box.serving import exchange
from inferrsi.harness.executor.serving.box_search import (
    BoxSearchError,
    CompoundBoxSearchProfile,
    EnrolledModule,
    ManagedBoxSearch,
    _AttachedLab,
)
from tests.box.repos.test_vllm_ascend_eager import (
    EXTRA_SOURCE,
    LAYER_SOURCE,
    FakeEngine,
    FakeNPU,
    _make_package,
    _make_worker,
)
from tests.box.repos.test_vllm_ascend_eager import (
    RUNNER_SOURCE as MODEL_RUNNER_SOURCE,
)

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Unix socket frontend")


class _Engine:
    def __init__(self, parent_hash):
        self.parent_hash = parent_hash
        self.operations = []
        self.closed = False

    async def collective_rpc(self, method, *, args, timeout):
        self.operations.append(method)
        if method == "box_boot":
            identity, config = args
            return [{
                "identity": identity, "pid": os.getpid() + 1, "rank": 0,
                "device": "npu:0", "device_prefix": "npu", "device_sync_sequence": 2,
                "prefix_cache_enabled": config["engine_args"]["enable_prefix_caching"],
                "observed_paths": config["source_roots"], "observed_versions": {},
            }]
        if method == "box_exchange":
            data, reset = args
            assert reset is False
            command = Command.parse(data)
            return [encode(receipt(command, command.expected, "ok", phase="observed", details={
                "module": RUNNER_MODULE, "source_hash": self.parent_hash,
                "patch_stack": [], "registered": True,
            }))]
        raise AssertionError(method)

    async def add_request(self, external_id, prompt, params):
        self.operations.append("generate")
        chunks = iter([False, True])

        async def get():
            return SimpleNamespace(request_id=external_id, finished=next(chunks))

        return SimpleNamespace(
            get=get, request_id="internal-" + external_id, close=lambda: None,
        )

    async def abort(self, request_id, *, internal):
        assert internal and request_id.startswith("internal-")
        self.operations.append("abort")

    def shutdown(self):
        self.closed = True


def test_delta_startup_requests_only_parent_digest():
    identity = Identity("instance", "lease", "npu-0", 0, "start")
    digest = source_hash("#" * 300000)

    async def handle(data):
        command = Command.parse(data)
        assert command.payload == {"module": RUNNER_MODULE, "delta": True}
        return encode(receipt(command, identity, "ok", phase="observed", details={
            "module": RUNNER_MODULE, "registered": True, "source_hash": digest,
            "patch_stack": [], "bindings": {},
        }))

    frontend = SimpleNamespace(
        config=VllmAscendConfig("fixture", allow_source_deltas=True), handle=handle
    )
    asyncio.run(serving._verify_parent(
        frontend, identity, {RUNNER_MODULE: digest}, monotonic() + 5
    ))


def test_ascend_bridge_routes_control_and_drains_final_application_output(tmp_path, monkeypatch):
    module = tmp_path / RUNNER_SOURCE
    module.parent.mkdir(parents=True)
    module.write_text("# synthetic worker source\n")
    # Use a short socket name relative to the process cwd for macOS sun_path limits.
    monkeypatch.chdir(tmp_path)
    socket = "bridge.sock"
    config = VllmAscendConfig(
        "fixture", source_roots={"vllm_ascend": str(tmp_path)},
        engine_args={"enable_prefix_caching": False}, allowed_modules=(RUNNER_MODULE,),
    )
    parent_hash = source_hash(module.read_text())
    engine = _Engine(parent_hash)
    monkeypatch.setattr(serving, "_start_engine", lambda config: (engine, dict))
    monkeypatch.setattr(serving.os, "getpgid", lambda pid: os.getpgrp())
    identity = Identity("instance", "lease", "npu-0", 0, "parent-activation")
    bootstrap = {
        "loaded_root": str(tmp_path), "loaded_revision": "parent-revision",
        "parent_hash": parent_hash, "profile": "enrollment",
        "identity": asdict(identity), "socket": socket,
    }

    async def verify():
        deadline = monotonic() + 5

        async def control(message):
            return await asyncio.to_thread(exchange, socket, message, deadline)

        async with serving.serve_eager_box(
            config, bootstrap, module=RUNNER_MODULE,
            loaded_revision="parent-revision", deadline=deadline,
        ) as app:
            startup = (await control({"action": "startup"}))["result"]
            assert startup.pop("pid") == os.getpid()
            command = Command("source", "source-op", "source-tx", deadline, identity, {})
            response = await control({"action": "transaction", "command": decode(command.wire())})
            assert response["result"]["operation_id"] == "source-op"
            await control({
                "action": "begin", "stage": {
                    "stage_id": "stage", "provenance": startup, "limit": 1, "deadline": deadline,
                },
            })
            emitted, final_started, final_delivered = [], asyncio.Event(), asyncio.Event()

            async def emit(output, lineage):
                emitted.append((output.request_id, lineage))
                if output.finished:
                    final_started.set()
                    await final_delivered.wait()

            generating = asyncio.create_task(app.generate("fixture", object(), emit,
                                                         stage_id="stage"))
            await final_started.wait()
            finishing = asyncio.create_task(control({
                "action": "finish", "stage_id": "stage", "deadline": deadline,
            }))
            await asyncio.sleep(0.01)
            assert not finishing.done()
            final_delivered.set()
            await generating
            result = (await finishing)["result"]
            assert result["requests"] == [emitted[-1][1]]
            assert len(emitted) == 2
            assert all(request_id == lineage["request_id"] for request_id, lineage in emitted)
            assert engine.operations == ["box_boot", "box_exchange", "box_exchange", "generate"]
            assert app._frontend.reset_items == ("requests",)

            async def cancelled(output, lineage):
                raise asyncio.CancelledError

            with pytest.raises(asyncio.CancelledError):
                await app.generate("fixture", object(), cancelled)
            assert engine.operations[-2:] == ["generate", "abort"]
            with pytest.raises(BoxError, match="admission is closed"):
                await app.generate("fixture", object(), emit)
        assert engine.closed

    asyncio.run(verify())


class _Device:
    type = "npu"
    index = 0

    def __str__(self):
        return "npu:0"


class _CompoundEngine(FakeEngine):
    def __init__(self, worker):
        super().__init__(None)
        self.worker = worker
        self.boot_overrides = {}
        self.closed = False

    async def collective_rpc(self, method, *, args, timeout):
        if method != "box_boot":
            return await super().collective_rpc(method, args, timeout)
        self.calls.append(method)
        reply = self.worker.box_boot(*args)
        if "error" not in reply:
            self.service = self.worker.box_service
            reply.update(pid=os.getpid() + 1, **self.boot_overrides)
        return [reply]

    async def add_request(self, external_id, prompt, params):
        # An engine worker does not inherit the frontend request context.
        request = super().add_request(external_id, prompt, params)
        return await Context().run(asyncio.create_task, request)

    def shutdown(self):
        self.closed = True


@pytest.fixture
def compound_bridge(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    runner_pkg, layers_pkg = "ascend_fixture_runner", "ascend_fixture_layers"
    runner_name, layer_name, helper = (
        f"{runner_pkg}.runner", f"{layers_pkg}.layers", f"{runner_pkg}.staged",
    )
    runner_root, runners = _make_package(
        workspace, runner_pkg, {"runner": MODEL_RUNNER_SOURCE, "extra": EXTRA_SOURCE}, monkeypatch,
    )
    layers_root, layers = _make_package(
        workspace, layers_pkg, {"layers": LAYER_SOURCE}, monkeypatch,
    )
    runner = runners[runner_name].FakeNPUModelRunner(layers[layer_name].LinearLayer())
    worker = AscendWorkerExtension()
    vars(worker).update(vars(_make_worker(runner, enable_prefix_caching=False)))
    worker.device = _Device()
    worker.box_backend = AscendDeviceBackend(npu=FakeNPU(), verify_profile=lambda: None)
    engine = _CompoundEngine(worker)
    monkeypatch.setattr(serving, "_start_engine", lambda config: (engine, dict))
    monkeypatch.setattr(serving.os, "getpgid", lambda pid: os.getpgrp())
    monkeypatch.chdir(tmp_path)

    modules = (runner_name, layer_name)
    parents = {runner_name: source_hash(MODEL_RUNNER_SOURCE), layer_name: source_hash(LAYER_SOURCE)}
    config = VllmAscendConfig(
        "fixture", source_roots={runner_pkg: str(runner_root), layers_pkg: str(layers_root)},
        engine_args={"enable_prefix_caching": False},
        module_prefixes=(f"{runner_pkg}.", f"{layers_pkg}."),
        allowed_modules=(*modules, f"{runner_pkg}.extra"), create_module_prefixes=(runner_pkg,),
    )
    identity = Identity("instance", "lease", "npu-0", 0, "parent-activation")
    bootstrap = {
        "loaded_root": str(workspace), "loaded_revision": "parent-revision",
        "parent_hash": runtime_manifest_digest(parents), "parent_modules": parents,
        "allow_compound": True, "profile": "compound-enrollment",
        "identity": asdict(identity), "socket": "compound.sock",
    }
    deadline = monotonic() + 20

    def start(configuration, **selection):
        return serving.serve_eager_box(
            configuration, bootstrap, loaded_revision="parent-revision", deadline=deadline,
            **selection,
        )

    async def control(action, **fields):
        return await asyncio.to_thread(exchange, bootstrap["socket"], {"action": action, **fields},
                                       deadline)

    async def transaction(operation, expected, payload):
        command_id = uuid4().hex
        command = Command(operation, command_id, command_id, deadline, Identity.parse(expected),
                          payload)
        return await control("transaction", command=decode(command.wire()))

    candidate = {
        runner_name: "from .staged import offset\n\n" + MODEL_RUNNER_SOURCE.replace(
            "return [base + i", "return [offset(base) + i",
        ),
        layer_name: LAYER_SOURCE.replace("return value + 10", "return value + 20"),
        helper: "def offset(value):\n    return value + 3\n",
    }
    patch = CompoundPatchSpec("candidate", tuple(
        PatchSpec(
            "candidate", name, identity.instance_id, identity.generation, parents.get(name),
            ("bias",) if name == layer_name else (), source,
            baseline_revision="parent-revision", candidate_revision="candidate-revision",
            action="create" if name == helper else "edit",
        ) for name, source in candidate.items()
    ))
    yield SimpleNamespace(
        bootstrap=bootstrap, config=config, engine=engine, modules=modules, helper=helper,
        parents=parents, deadline=deadline, start=start, control=control,
        transaction=transaction, patch=patch.payload(), workspace=workspace,
        active={name: source_hash(source) for name, source in candidate.items()},
    )
    sys.modules.pop(helper, None)


@pytest.mark.parametrize("selection", ["both", "neither", "empty", "duplicate"])
def test_ascend_bridge_requires_one_module_selector(compound_bridge, selection):
    bridge = compound_bridge
    first, _ = bridge.modules
    kwargs = {
        "both": {"module": first, "modules": bridge.modules},
        "neither": {},
        "empty": {"modules": ()},
        "duplicate": {"modules": (first, first)},
    }[selection]

    async def verify():
        with pytest.raises(BoxError) as failure:
            async with bridge.start(bridge.config, **kwargs):
                pytest.fail("invalid selector opened admission")
        assert failure.value.code == "invalid_request"

    asyncio.run(verify())
    assert not bridge.engine.calls


@pytest.mark.parametrize("fault,code,starts_engine", [
    ("missing_manifest_module", "binding_mismatch", False),
    ("invalid_module_digest", "binding_mismatch", False),
    ("manifest_digest", "binding_mismatch", False),
    ("missing_root", "binding_mismatch", False),
    ("outside_module_root", "binding_mismatch", False),
    ("extra_preload", "binding_mismatch", False),
    ("observed_path", "in_doubt", True),
    ("missing_loaded_module", "binding_mismatch", True),
    ("extra_registered_module", "binding_mismatch", True),
    ("source_hash", "binding_mismatch", True),
])
def test_ascend_compound_bridge_rejects_unproven_startup(
    compound_bridge, tmp_path, monkeypatch, fault, code, starts_engine,
):
    bridge = compound_bridge
    first, second = bridge.modules
    second_pkg = second.split(".")[0]
    config = bridge.config
    roots = dict(config.source_roots)
    if fault == "missing_manifest_module":
        del bridge.parents[second]
        bridge.bootstrap["parent_hash"] = runtime_manifest_digest(bridge.parents)
    elif fault == "invalid_module_digest":
        bridge.parents[second] = "invalid"
    elif fault == "manifest_digest":
        bridge.bootstrap["parent_hash"] = "0" * 64
    elif fault == "missing_root":
        del roots[second_pkg]
        config = replace(config, source_roots=roots)
    elif fault == "outside_module_root":
        config = replace(config, source_roots={**roots, second: str(tmp_path.parent)})
    elif fault == "extra_preload":
        config = replace(config, preload_modules=(bridge.helper,))
    elif fault == "observed_path":
        bridge.engine.boot_overrides["observed_paths"] = {**roots, second_pkg: str(tmp_path.parent)}
    elif fault == "missing_loaded_module":
        monkeypatch.delitem(sys.modules, second)
    elif fault == "extra_registered_module":
        bridge.engine.boot_overrides["managed_modules"] = [first, second, bridge.helper]
    elif fault == "source_hash":
        bridge.parents[second] = "0" * 64
        bridge.bootstrap["parent_hash"] = runtime_manifest_digest(bridge.parents)

    async def verify():
        with pytest.raises(BoxError) as failure:
            async with bridge.start(config, modules=bridge.modules):
                pytest.fail("unproven worker opened admission")
        assert failure.value.code == code

    asyncio.run(verify())
    assert bridge.engine.closed is starts_engine
    assert not (tmp_path / bridge.bootstrap["socket"]).exists()


def test_ascend_compound_bridge_recovers_prepare_and_settles_harness_stages(
    compound_bridge, monkeypatch,
):
    bridge = compound_bridge
    runner, layer = bridge.modules
    modules = {
        edit["module"]: EnrolledModule(
            edit["module"], edit["module"].replace(".", "/") + ".py", tuple(edit["targets"]),
        ) for edit in bridge.patch["edits"]
    }
    helper_package = bridge.helper.partition(".")[0]
    profile = CompoundBoxSearchProfile(
        id="fixture", qualification="cpu", device="npu-0", conditions_digest="conditions",
        protocol_digest="protocol", modules=(modules[runner], modules[layer]),
        workload="generate", workload_input={"prompt": "abc", "sampling_params": {"max_tokens": 3}},
        reset_items=("requests",), warmup_requests=1, participant="npu-0",
        create_module_roots=((helper_package, helper_package),), worker_check_evidence=True,
    )
    settings = {"sampling": {"stage_timeout_seconds": 5}, "quality": {"samples": 1}}
    managed = ManagedBoxSearch(bridge.workspace, profile, settings, None)
    managed.end = bridge.deadline
    managed.socket = Path(bridge.bootstrap["socket"])
    managed.process = SimpleNamespace(pid=os.getpid(), poll=lambda: None)
    managed.owner = {"pid": os.getpid(), "process_group_id": os.getpgrp()}
    managed.start_identity = Identity.parse(bridge.bootstrap["identity"])
    bridge.bootstrap["profile"] = profile.registration
    managed._load_parent(bridge.workspace, bridge.bootstrap["loaded_revision"])

    candidate_root = bridge.workspace.with_name("candidate")
    for edit in bridge.patch["edits"]:
        path = candidate_root / modules[edit["module"]].module_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(edit["source"], encoding="utf-8")
    delta = {
        "edits": [asdict(module) for module in profile.runtime_modules],
        "creates": [(bridge.helper, modules[bridge.helper].module_path, "worker")],
    }

    async def startup():
        value = (await bridge.control("startup"))["result"]
        assert value.pop("pid") == os.getpid()
        return value

    async def incomplete_check(method, args, timeout):
        if method == "box_finish":
            reply = decode(bridge.engine.worker.box_finish(*args))
            assert reply["code"] == "ok", reply
            del reply["details"]["source_hashes"][layer]
            return [encode(reply)]

    async def check(expected, hashes, token_ids):
        reply = (await bridge.transaction("check", expected, {
            "workload": "generate",
            "input": {"prompt": "abc", "sampling_params": {"max_tokens": 3}},
        }))["result"]
        assert reply["code"] == "ok", reply
        assert reply["identity"] == expected
        details = reply["details"]
        assert details["source_hashes"] == hashes
        assert details["output"]["token_ids"] == token_ids
        assert details["witnesses"][f"{runner}:FakeNPUModelRunner.step_tokens"]["hit"]
        assert details["witnesses"][f"{layer}:bias"]["hit"]
        if bridge.helper in hashes:
            assert details["witnesses"][f"{bridge.helper}:offset"]["hit"]

    async def activate(workspace, revision, pending):
        evidence = {}
        await asyncio.to_thread(
            managed.open, workspace, argv=(), environment={}, expected={"revision": revision},
            pending=pending, end=bridge.deadline, close_external=None, evidence=evidence,
            on_launch_rejected=None,
        )
        return evidence

    async def sample(app, provenance, token_ids, *, wrong_artifact=None):
        scope = await asyncio.to_thread(managed.begin_stage, "quality", bridge.deadline)
        stage, _ = scope
        delivered = []

        async def emit(output, lineage):
            assert output.outputs[0].token_ids == token_ids
            assert output.request_id == lineage["request_id"]
            delivered.append(lineage)

        await app.generate("abc", {"max_tokens": 3}, emit, stage_id=stage)
        lineage, = delivered
        assert lineage == {**provenance, "stage_id": stage, "request_id": lineage["request_id"]}
        definition = {"id": "quality"}
        if wrong_artifact is not None:
            with pytest.raises(BoxSearchError, match="stale or incompatible Box request evidence"):
                await asyncio.to_thread(
                    managed.finish_stage, scope,
                    {"box_requests": [{**lineage, "artifact_id": wrong_artifact}]},
                    bridge.deadline, definition,
                )
            return
        await asyncio.to_thread(
            managed.finish_stage, scope, {"box_requests": delivered}, bridge.deadline, definition,
        )
        assert definition["box_request_audit"]["requests"] == [lineage]

    async def verify():
        async with bridge.start(bridge.config, modules=bridge.modules) as app:
            endpoint = bridge.engine.service.endpoint
            assert set(app.worker["managed_modules"]) == set(bridge.modules)
            managed.box = await asyncio.to_thread(Box, _AttachedLab(managed), timeout=5)
            with monkeypatch.context() as fault:
                fault.setattr(bridge.engine, "rpc_override", incomplete_check)
                with pytest.raises(
                    BoxSearchError, match="did not prove the active runtime manifest",
                ):
                    await activate(
                        bridge.workspace, bridge.bootstrap["loaded_revision"], {"role": "parent"},
                    )
            parent_evidence = await activate(
                bridge.workspace, bridge.bootstrap["loaded_revision"], {"role": "parent"},
            )
            parent = await startup()
            assert parent == parent_evidence["activation"]
            assert parent["worker_check_evidence"] is True
            assert parent["modules"] == bridge.parents
            assert parent["artifact_id"] == "sha256:" + runtime_manifest_digest(bridge.parents)
            initial_identity = parent["identity"]
            await sample(app, parent, [26, 27, 28])

            first_prepare = endpoint.log.modules[runner].prepare
            prepared = []

            def record_first(*args, **kwargs):
                plan = first_prepare(*args, **kwargs)
                prepared.append(runner)
                return plan

            def reject_second(*args, **kwargs):
                assert prepared == [runner]
                raise BoxError("invalid_request", "synthetic second module prepare failure")

            calls = len(bridge.engine.calls)
            with monkeypatch.context() as fault:
                fault.setattr(endpoint.log.modules[runner], "prepare", record_first)
                fault.setattr(endpoint.log.modules[layer], "prepare", reject_second)
                rejection = (await bridge.transaction(
                    "install", initial_identity, bridge.patch,
                ))["result"]
            assert rejection["phase"] == "rejected"
            assert rejection["code"] == "invalid_request"
            assert rejection["identity"] == initial_identity
            assert bridge.engine.calls[calls:] == ["pause", "box_prepare", "resume"]
            assert not endpoint.log.stack and not bridge.engine.paused
            assert await startup() == parent
            await check(initial_identity, bridge.parents, [26, 27, 28])

            candidate_evidence = await activate(
                candidate_root, "candidate-revision", {"role": "candidate", "box_delta": delta},
            )
            installed = candidate_evidence["install"]
            assert installed["code"] == "ok", installed
            assert installed["details"]["source_hashes"] == bridge.active
            candidate = await startup()
            assert candidate == candidate_evidence["activation"]
            assert candidate["identity"] == installed["identity"]
            assert candidate["identity"]["generation"] == initial_identity["generation"] + 1
            assert candidate["modules"] == bridge.active
            assert candidate["artifact_id"] == "sha256:" + runtime_manifest_digest(bridge.active)
            await check(candidate["identity"], bridge.active, [49, 50, 51])

            await sample(app, candidate, [49, 50, 51])
            await sample(app, candidate, [49, 50, 51], wrong_artifact=parent["artifact_id"])

            await asyncio.to_thread(managed.restored, candidate_evidence)
            removed = candidate_evidence["uninstall"]
            assert removed["code"] == "ok", removed
            assert removed["details"]["source_hashes"] == bridge.parents
            restored_identity = asdict(managed.box.identity)
            assert await startup() == {**parent, "identity": restored_identity}
            assert bridge.helper not in endpoint.log.modules
            assert bridge.helper not in sys.modules
            package, _, leaf = bridge.helper.rpartition(".")
            assert leaf not in vars(sys.modules[package])
            await check(restored_identity, bridge.parents, [26, 27, 28])
        assert bridge.engine.closed

    try:
        asyncio.run(verify())
    finally:
        managed._scratch.cleanup()


def test_ascend_compound_bridge_rejects_helper_outside_checkout(
    compound_bridge, tmp_path, monkeypatch,
):
    bridge = compound_bridge
    dependency = "ascend_fixture_dependency"
    root, _ = _make_package(tmp_path / "dependency", dependency, {}, monkeypatch)
    config = replace(
        bridge.config, source_roots={**bridge.config.source_roots, dependency: str(root)},
        create_module_prefixes=(*bridge.config.create_module_prefixes, dependency),
    )
    helper = replace(PatchSpec.parse(bridge.patch["edits"][-1]), module=f"{dependency}.helper")
    patch = CompoundPatchSpec(helper.patch_id, (helper,))

    async def verify():
        async with bridge.start(config, modules=bridge.modules) as app:
            assert app.worker["observed_paths"][dependency] == str(root.resolve())
            before = await bridge.control("startup")
            reply = (await bridge.transaction(
                "install", bridge.bootstrap["identity"], patch.payload(),
            ))["result"]
            assert reply["phase"] == "rejected"
            assert reply["code"] == "restart_required"
            assert "outside the enrolled checkout" in reply["details"]["reason"]
            assert await bridge.control("startup") == before
            assert helper.module not in sys.modules
            assert not bridge.engine.service.endpoint.log.stack and not bridge.engine.paused

    asyncio.run(verify())


def test_ascend_compound_bridge_isolates_a_forged_install_receipt(compound_bridge):
    bridge = compound_bridge

    async def forge(method, args, timeout):
        if method == "box_exchange" and Command.parse(args[0]).operation == "install":
            result = decode(bridge.engine.worker.box_exchange(*args))
            assert result["code"] == "ok", result
            del result["details"]["source_hashes"][bridge.helper]
            return [encode(result)]
        return None

    async def verify():
        async with bridge.start(bridge.config, modules=bridge.modules) as app:
            bridge.engine.rpc_override = forge
            install = await bridge.transaction(
                "install", bridge.bootstrap["identity"], bridge.patch,
            )
            assert install["error"] == "in_doubt"
            assert (await bridge.control("startup"))["error"] == "in_doubt"
            with pytest.raises(BoxError) as blocked:
                await app.generate("abc", {"max_tokens": 3}, None)
            assert blocked.value.code == "unsafe_point"
            assert "generate" not in bridge.engine.calls
        assert bridge.engine.closed

    asyncio.run(verify())
