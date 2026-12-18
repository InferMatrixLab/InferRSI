"""Real PyTorch CPU modules on two Box participants, with no inference-engine checkout."""

from __future__ import annotations

import importlib
import multiprocessing as mp
import os
import sys
from contextlib import nullcontext
from dataclasses import asdict, replace
from importlib.util import find_spec
from time import monotonic
from types import SimpleNamespace
from weakref import ref

import pytest

from inferrsi.box.control import Box
from inferrsi.box.kernel.buffer_repair import BufferRepair
from inferrsi.box.kernel.journal import Journal
from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import BoxError, Command, Identity
from inferrsi.box.repos.vllm_common.config import VllmConfig
from inferrsi.box.repos.vllm_common.participants import Participants
from inferrsi.box.repos.vllm_common.worker_base import WorkerService

pytestmark = pytest.mark.skipif(find_spec("torch") is None, reason="requires CPU PyTorch")

MODULE = "buffer_attachment_model"
PARENT = '''import torch


class Layer(torch.nn.Module):
    def __init__(self, offset):
        super().__init__()
        self.register_buffer("seed", torch.arange(offset, offset + 3, dtype=torch.float32))
        self.register_buffer("factor", torch.tensor([offset + 1.0]))

    def forward(self, value):
        return float(self.seed.sum()) + value
'''
CANDIDATE = PARENT.replace(
    "\n    def forward",
    '        self.register_buffer("rotary", self.seed.clone(), persistent=False)\n'
    '        self.register_buffer("scale", self.factor.clone(), persistent=False)\n'
    "\n    def forward",
).replace("float(self.seed.sum())", "float(self.rotary.sum()) * float(self.scale[0])")
RULES = {
    "Layer": {
        "rotary": {"source": "seed", "derive": "clone_buffer", "persistent": False},
        "scale": {"source": "factor", "derive": "clone_buffer", "persistent": False},
    },
}


class _CPUBackend:
    def validate_worker(self, worker, config):
        pass

    def device_context(self, worker):
        return nullcontext()

    def synchronize(self, worker):
        pass


def _state(layer):
    return {
        "names": list(layer._buffers),
        "values": {name: value.tolist() if value is not None else None
                   for name, value in layer.named_buffers()},
        "non_persistent": sorted(layer._non_persistent_buffers_set),
        "state_dict": {name: value.tolist() for name, value in layer.state_dict().items()},
        "output": layer(3),
    }


def _worker(pipe, root, identity, rank, enabled):
    import torch

    sys.path.insert(0, str(root))
    model = importlib.import_module(MODULE)
    with torch.no_grad():
        layers = [model.Layer(rank * 10 + index + 1) for index in range(2)]
    original = tuple((ref(layer), ref(layer.seed), ref(layer.factor)) for layer in layers)
    reader = model.Layer.forward
    runner = SimpleNamespace(layers=layers)
    config = VllmConfig(
        "cpu-fixture",
        allowed_modules=(MODULE,),
        allowed_targets=(f"{MODULE}:Layer.__init__", f"{MODULE}:Layer.forward"),
        preload_modules=(MODULE,),
    )
    options = {"allow_buffer_attachments": True} if enabled else {}
    service = WorkerService(
        SimpleNamespace(model_runner=runner), _CPUBackend(), config, identity,
        native_http=True, prefix_cache_enabled=False,
        **options,
    )
    observations = []
    retained = []
    retired = None
    watched_attachments = ()
    registrations_at_failed_reset = None

    def inject(fault):
        nonlocal retired
        if fault == "null_slot":
            layers[0].register_buffer("rotary", None)
        elif fault == "hook":
            torch.nn.modules.module.register_module_buffer_registration_hook(
                lambda *_: observations.append("registered")
            )
        elif fault == "live_subclass":
            class Subclass(model.Layer):
                pass

            layers.append(Subclass(1))
        elif fault == "partial_init":
            layers.append(model.Layer.__new__(model.Layer))
        elif fault == "unmanaged":
            retained.append(model.Layer(0))
        elif fault in {"inventory_drift", "source_drift"}:
            verify_install = BufferRepair.verify_install

            def change_after_prepare(repair):
                if fault == "inventory_drift":
                    layers[0] = model.Layer(9)
                else:
                    layers[0].seed.add_(0)
                verify_install(repair)

            BufferRepair.verify_install = change_after_prepare
        elif fault in {"partial_commit", "uninstall_commit"}:
            reset = service.state.reset

            def fail_after_write():
                nonlocal registrations_at_failed_reset
                service.state.reset = reset
                registrations_at_failed_reset = [list(layer._buffers) for layer in layers[:2]]
                raise RuntimeError("injected reset failure after buffer writes")

            service.state.reset = fail_after_write
        elif fault == "partial_slot":
            write = Journal.set

            def fail_before_flag(journal, slot, value):
                if type(slot.owner) is set:
                    Journal.set = write
                    assert layers[0].rotary is not None
                    raise RuntimeError("injected failure between registration and flag writes")
                write(journal, slot, value)

            Journal.set = fail_before_flag
        else:
            value = layers[0].rotary
            retired = ref(value)
            if fault == "dirty_version":
                value.add_(0)
            elif fault == "dirty_content":
                value.data.fill_(99)
            elif fault == "replaced_binding":
                layers[0]._buffers["rotary"] = value.clone()
            elif fault == "retained_tensor":
                retained.append(value)
            elif fault == "retained_storage":
                # Detach shares StorageImpl without retaining the original Python Tensor.
                retained.append(value.detach())
            elif fault == "dirty_flag":
                layers[0]._non_persistent_buffers_set.remove("rotary")
            else:
                raise AssertionError(fault)

    pipe.send(os.getpid())
    while True:
        name, args = pipe.recv()
        if name == "close":
            break
        if name == "inspect":
            pipe.send({
                "states": [_state(layer) for layer in layers[:2] if hasattr(layer, "_buffers")],
                "hook_calls": observations,
                "tensor_retired": retired is not None and retired() is None,
                "registrations_at_failed_reset": registrations_at_failed_reset,
                "same_attachment_bindings": bool(watched_attachments) and all(
                    tensor() is not None and layers[index]._buffers.get(buffer_name) is tensor()
                    for index, buffer_name, tensor in watched_attachments
                ),
                "attachments_released": bool(watched_attachments) and all(
                    tensor() is None for _, _, tensor in watched_attachments
                ),
                "original_bindings": model.Layer.forward is reader and all(
                    layer is obj() and layer.seed is seed() and layer.factor is factor()
                    for layer, (obj, seed, factor) in zip(layers, original)
                ),
            })
        elif name == "watch_attachments":
            watched_attachments = tuple(
                (index, buffer_name, ref(layer._buffers[buffer_name]))
                for index, layer in enumerate(layers[:2])
                for buffer_name in RULES["Layer"]
            )
            pipe.send(True)
        elif name == "cold":
            scope = {}
            exec(args[0], scope)
            pipe.send([_state(scope["Layer"](rank * 10 + index + 1)) for index in range(2)])
        elif name == "inject":
            inject(*args)
            pipe.send(True)
        else:
            try:
                result = service.dispatch(name, *args)
                error = None
            except BoxError as exc:
                result, error = None, exc.code
            pipe.send((result, error, asdict(service.endpoint.identity)))


class _Lab:
    reset_items = ("requests",)

    def __init__(self, root, enabled):
        self.identity = Identity("buffer-instance", "buffer-lease", "cpu-group", 0, "buffer-parent")
        self.root, self.enabled = root, enabled
        self.context = mp.get_context("spawn")
        self.children = []
        self.participants = Participants.from_workers(self)
        self.calls = []
        self.drop = None
        self.expire = None

    def start(self, deadline):
        for rank in range(2):
            channel, child = self.context.Pipe()
            process = self.context.Process(
                target=_worker, args=(child, self.root, self.identity, rank, self.enabled),
            )
            process.start()
            child.close()
            self.children.append((process, channel))
            assert self._receive(channel, deadline) == process.pid
        return self.identity

    def cleanup(self, deadline):
        for process, channel in self.children:
            if process.is_alive():
                channel.send(("close", ()))
                process.join(max(0.0, deadline - monotonic()))
                if process.is_alive():
                    process.kill()
                    process.join()
            channel.close()
        return not any(process.is_alive() for process, _ in self.children)

    @staticmethod
    def _receive(channel, deadline):
        if not channel.poll(max(0.0, deadline - monotonic())):
            raise TimeoutError("CPU fixture RPC expired")
        return channel.recv()

    def ask(self, rank, name, *args):
        _, channel = self.children[rank]
        channel.send((name, args))
        return self._receive(channel, monotonic() + 10)

    def call(self, action, command, *args, valid_identities):
        self.calls.append(action)
        for _, channel in self.children:
            channel.send((action, (command.wire(), *args)))
        frames = {}
        for rank, (process, channel) in enumerate(self.children):
            result, error, identity = self._receive(channel, command.deadline)
            if (action, rank) == self.drop:
                result, error = None, "missing_receipt"
            if identity not in valid_identities:
                raise AssertionError(f"unexpected worker identity for {action}: {identity}")
            frames[f"workers/rank{rank}"] = dict(
                result=result, error=error, identity=identity, rank=rank, pid=process.pid,
                role="worker", device="cpu", operation_id=command.operation_id, phase=action,
                transaction_id=command.transaction_id,
            )
        if action == self.expire:
            raise TimeoutError("injected lost modification deadline")
        return frames

    def exchange(self, data, deadline, cancellation):
        command = Command.parse(data)
        if command.operation == "source":
            response, self.identity = self.participants.source(command)
        else:
            response, self.identity = self.participants.mutate(
                command, cache_enabled=False, reset_cache=lambda: True, isolated=lambda: False,
            )
        return response


@pytest.fixture
def box_group(tmp_path):
    (tmp_path / f"{MODULE}.py").write_text(PARENT, encoding="utf-8")
    groups = []

    def launch(*, enabled=True):
        lab = _Lab(tmp_path, enabled)
        box = Box(lab, timeout=20.0)
        groups.append(box)
        assert len({process.pid for process, _ in lab.children}) == 2
        source = box.source(MODULE)
        assert source["code"] == "ok", source
        return lab, box, PatchSpec(
            patch_id="derived-buffers",
            module=MODULE,
            source=CANDIDATE,
            targets=(),
            instance_id=box.identity.instance_id,
            generation=box.identity.generation,
            base_hash=source["details"]["source_hash"],
            attach_buffers=RULES,
        )

    yield launch
    for box in groups:
        assert box.close()


@pytest.mark.parametrize(("name", "source"), [("rotary", "seed"), ("derived", "factor")])
def test_attach_buffers_matches_cold_build_and_restores_parent(box_group, name, source):
    lab, box, patch = box_group()
    candidate = patch.source.replace('"rotary"', f'"{name}"').replace("self.rotary", f"self.{name}")
    patch = replace(
        patch,
        source=candidate.replace("self.seed.clone()", f"self.{source}.clone()"),
        attach_buffers={"Layer": {
            name: {**RULES["Layer"]["rotary"], "source": source},
            "scale": RULES["Layer"]["scale"],
        }},
    )
    before = [lab.ask(rank, "inspect")["states"] for rank in range(2)]
    assert len({before[0][0]["output"], before[1][0]["output"]}) == 2
    assert box.install(patch, rebuild=["recapture"])["code"] == "invalid_request"
    assert "commit" not in lab.calls
    result = box.install(patch)
    assert result["code"] == "ok", result["details"]
    for rank in range(2):
        key = f"{MODULE}:Layer.__init__"
        receipt = result["details"]["participants"][f"workers/rank{rank}"]
        assert receipt["buffer_attachments"] == {key: {"instances": 2, "buffer_writes": 4}}
        hot = lab.ask(rank, "inspect")["states"]
        assert hot == lab.ask(rank, "cold", patch.source)
        assert [state["state_dict"] for state in hot] == [
            state["state_dict"] for state in before[rank]
        ]
        assert all(state["non_persistent"] == [name, "scale"] for state in hot)
    result = box.uninstall()
    assert result["code"] == "ok", result["details"]
    assert [lab.ask(rank, "inspect")["states"] for rank in range(2)] == before
    assert all(lab.ask(rank, "inspect")["original_bindings"] for rank in range(2))
    assert box.source(MODULE)["details"]["source"] == PARENT


@pytest.mark.parametrize("fault", [
    "disabled", "unregistered_source", "unknown_derivation", "constructor_mismatch", "null_slot",
    "hook", "live_subclass", "partial_init", "unmanaged", "inventory_drift", "source_drift",
])
def test_rank_preflight_failure_writes_neither_participant(box_group, fault):
    lab, box, patch = box_group(enabled=fault != "disabled")
    if fault == "unknown_derivation":
        patch = replace(patch, attach_buffers={
            "Layer": {"rotary": {**RULES["Layer"]["rotary"], "derive": "caller_function"}},
        })
    elif fault == "unregistered_source":
        patch = replace(
            patch,
            source=patch.source.replace("self.seed.clone()", "self.absent.clone()"),
            attach_buffers={"Layer": {
                **RULES["Layer"], "rotary": {**RULES["Layer"]["rotary"], "source": "absent"},
            }},
        )
    elif fault == "constructor_mismatch":
        patch = replace(
            patch, source=patch.source.replace("self.seed.clone()", "self.factor.clone()"),
        )
    elif fault != "disabled":
        lab.ask(1, "inject", fault)
    result = box.install(patch)
    assert result["code"] == ("invalid_request" if fault == "unknown_derivation" else
                              "restart_required"), result
    if fault == "disabled":
        assert result["details"]["reason"] == "buffer attachments are disabled"
    elif fault == "unregistered_source":
        assert "CPU tensor" in result["details"]["reason"]
    assert "commit" not in lab.calls
    for rank in range(2):
        observed = lab.ask(rank, "inspect")
        assert not observed["hook_calls"]
        assert all(not state["non_persistent"] for state in observed["states"])
        assert all("scale" not in state["names"] for state in observed["states"])
        if fault != "null_slot" or rank == 0:
            assert all("rotary" not in state["names"] for state in observed["states"])


@pytest.mark.parametrize("lose_receipt", [False, True])
@pytest.mark.parametrize("fault", ["partial_commit", "partial_slot"])
def test_partial_commit_needs_both_rollback_receipts(box_group, lose_receipt, fault):
    lab, box, patch = box_group()
    before = [lab.ask(rank, "inspect")["states"] for rank in range(2)]
    lab.ask(1, "inject", fault)
    if lose_receipt:
        lab.drop = ("rollback", 1)
    result = box.install(patch)
    assert "rollback" in lab.calls
    assert result["code"] == ("in_doubt" if lose_receipt else "rolled_back"), result
    assert box.isolated is lose_receipt
    assert [lab.ask(rank, "inspect")["states"] for rank in range(2)] == before
    if fault == "partial_commit":
        observed = lab.ask(1, "inspect")["registrations_at_failed_reset"]
        assert observed == [state["names"] + list(RULES["Layer"]) for state in before[1]]


def test_failed_uninstall_restores_both_participants_and_can_be_retried(box_group):
    lab, box, patch = box_group()
    before = [lab.ask(rank, "inspect")["states"] for rank in range(2)]
    result = box.install(patch)
    assert result["code"] == "ok", result
    installed = [lab.ask(rank, "inspect")["states"] for rank in range(2)]
    for rank in range(2):
        assert lab.ask(rank, "watch_attachments")

    lab.ask(1, "inject", "uninstall_commit")
    result = box.uninstall()
    assert result["code"] == "rolled_back", result
    assert "rollback" in lab.calls
    assert not box.isolated
    restored = [lab.ask(rank, "inspect") for rank in range(2)]
    assert restored[1]["registrations_at_failed_reset"] == [state["names"] for state in before[1]]
    assert [snapshot["states"] for snapshot in restored] == installed
    assert all(snapshot["same_attachment_bindings"] for snapshot in restored)
    assert box.source(MODULE)["details"]["source"] == patch.source

    result = box.uninstall()
    assert result["code"] == "ok", result
    released = [lab.ask(rank, "inspect") for rank in range(2)]
    assert [snapshot["states"] for snapshot in released] == before
    assert all(snapshot["attachments_released"] and snapshot["original_bindings"]
               for snapshot in released)
    assert box.source(MODULE)["details"]["source"] == PARENT


def test_modification_timeout_isolates_the_group(box_group):
    lab, box, patch = box_group()
    lab.expire = "commit"
    assert box.install(patch)["code"] == "in_doubt"
    assert box.isolated
    assert box.source(MODULE)["code"] == "in_doubt"


@pytest.mark.parametrize("fault", [
    "dirty_version", "dirty_content", "replaced_binding", "dirty_flag",
    "retained_tensor", "retained_storage",
])
def test_unproved_uninstall_isolates_the_group(box_group, fault):
    lab, box, patch = box_group()
    result = box.install(patch)
    assert result["code"] == "ok", result["details"]
    lab.ask(1, "inject", fault)
    result = box.uninstall()
    assert result["code"] == "in_doubt", result
    assert box.isolated
    assert box.source(MODULE)["code"] == "in_doubt"
    if fault == "retained_storage":
        assert lab.ask(1, "inspect")["tensor_retired"]
