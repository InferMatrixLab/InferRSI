"""Real FSDP2 wrapped-module contract, opt-in because torch is not a CI dependency.

Run with ``INFERRSI_FSDP_TEST=1`` on a host that has torch; the default CI job
skips this module so the box suite stays dependency-free.
"""

from __future__ import annotations

import importlib
import os
import sys
from contextlib import nullcontext
from time import monotonic
from types import SimpleNamespace

import pytest

from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import Command, Identity, decode, source_hash
from inferrsi.box.repos.vllm_omni import VllmOmniConfig
from inferrsi.box.repos.vllm_omni.worker import DiffusionWorkerService

pytestmark = pytest.mark.skipif(
    os.environ.get("INFERRSI_FSDP_TEST") != "1",
    reason="set INFERRSI_FSDP_TEST=1 to run the real FSDP2 contract",
)


def _worker():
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
        stage_id=0,
        num_gpus=1,
        enforce_eager=True,
        diffusion_use_graph=False,
        enable_cuda_graph=False,
        step_execution=False,
        parallel_config=parallel,
    )
    return SimpleNamespace(
        stage_id=0,
        od_config=od_config,
        device=SimpleNamespace(type="npu", index=0),
        model_runner=SimpleNamespace(pipeline=SimpleNamespace(), denoise_graph_runner=None),
    )


def test_patch_inside_a_real_fully_shard_module(tmp_path, monkeypatch):
    # Imported here, not at module scope: the skip marker must keep the default suite free of a
    # torch import, which alone costs over a minute on some hosts.
    torch = pytest.importorskip("torch")
    dist = pytest.importorskip("torch.distributed")
    fsdp = pytest.importorskip("torch.distributed.fsdp")

    pkg = "omni_fsdp_real_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    base = chr(10).join(
        [
            "import torch",
            "",
            "",
            "class Block(torch.nn.Module):",
            "    def forward(self, x):",
            "        return self.forward_step(x)",
            "",
            "    def forward_step(self, x):",
            "        return x + 1",
            "",
        ]
    )
    (pkg_dir / "block.py").write_text(base, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    importlib.invalidate_caches()
    importlib.import_module(pkg)
    block = importlib.import_module(f"{pkg}.block")

    init_file = tmp_path / "gloo-init"
    created_group = False
    if not dist.is_initialized():
        dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=0, world_size=1)
        created_group = True
    try:
        instance = block.Block()
        mesh = dist.init_device_mesh("cpu", (dist.get_world_size(),))
        wrapped = fsdp.fully_shard(instance, mesh=mesh)
        assert wrapped is instance
        wrapped_class = type(instance).__name__
        assert wrapped_class.startswith("FSDP")
        assert instance.forward_step(torch.ones(2))[0].item() == 2.0

        calls = []
        handle = instance.register_forward_pre_hook(lambda module, args: calls.append(1))

        cfg = VllmOmniConfig(model="demo", module_prefixes=(f"{pkg}.",))
        backend = SimpleNamespace(
            validate_worker=lambda worker, config: None,
            device_context=lambda worker: nullcontext(),
            synchronize=lambda worker: None,
        )
        identity = Identity("inst", "lease-1", "stage0-rank0", 0, "act-0")
        service = DiffusionWorkerService(_worker(), backend, cfg, identity)

        # Exercise rollback before finalization on a pending install first.
        pending_current = service.endpoint.identity
        pending_patch = PatchSpec(
            patch_id="p-fsdp-rollback",
            module=f"{pkg}.block",
            instance_id=pending_current.instance_id,
            generation=pending_current.generation,
            base_hash=source_hash(base),
            targets=("Block.forward_step",),
            source=base.replace("+ 1", "+ 11"),
        )
        pending_cmd = Command(
            "install",
            "tx-fsdp-rollback",
            "tx-fsdp-rollback",
            monotonic() + 30.0,
            pending_current,
            pending_patch.payload(),
        )
        assert service.prepare(pending_cmd) == {"authorized": "tx-fsdp-rollback"}
        assert decode(service.group_commit(pending_cmd))["code"] == "ok"
        assert instance.forward_step(torch.ones(2))[0].item() == 12.0
        assert decode(service.group_rollback(pending_cmd))["code"] == "rolled_back"
        assert id(instance) == id(wrapped)
        assert type(instance).__name__ == wrapped_class
        with torch.no_grad():
            rolled_back_out = instance(torch.ones(2))
        assert rolled_back_out[0].item() == 2.0
        assert len(calls) == 1

        current = service.endpoint.identity
        patched = PatchSpec(
            patch_id="p-fsdp-real",
            module=f"{pkg}.block",
            instance_id=current.instance_id,
            generation=current.generation,
            base_hash=source_hash(base),
            targets=("Block.forward_step",),
            source=base.replace("+ 1", "+ 7"),
        )
        cmd = Command(
            "install",
            "tx-fsdp-real",
            "tx-fsdp-real",
            monotonic() + 30.0,
            current,
            patched.payload(),
        )
        assert service.prepare(cmd) == {"authorized": "tx-fsdp-real"}
        assert decode(service.group_commit(cmd))["code"] == "ok"
        assert service.group_finalize(cmd) is True

        assert id(instance) == id(wrapped)
        assert type(instance).__name__ == wrapped_class
        assert instance.forward_step(torch.ones(2))[0].item() == 8.0
        with torch.no_grad():
            patched_out = instance(torch.ones(2))
        assert patched_out[0].item() == 8.0
        assert len(calls) == 2

        undo = Command(
            "uninstall",
            "tx-fsdp-real-undo",
            "tx-fsdp-real-undo",
            monotonic() + 30.0,
            service.endpoint.identity,
            {"patch_id": "p-fsdp-real"},
        )
        assert service.prepare(undo) == {"authorized": "tx-fsdp-real-undo"}
        assert decode(service.group_commit(undo))["code"] == "ok"
        assert service.group_finalize(undo) is True
        with torch.no_grad():
            restored_out = instance(torch.ones(2))
        assert restored_out[0].item() == 2.0
        assert type(instance).__name__ == wrapped_class
        assert len(calls) == 3
        handle.remove()
    finally:
        if created_group and dist.is_initialized():
            dist.destroy_process_group()
        for name in (pkg, f"{pkg}.block"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()
