"""Private TP2 worker for *reviewed* development variants. Never used for final."""

import argparse
import gc
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import golden
import torch
import torch.distributed as dist
from runner import digest, private_queue, read, verify_source, write


def gather(value):
    values = [None, None]
    dist.all_gather_object(values, value)
    return values


def versions(layers):
    return [(id(p), p._version) for layer in layers for p in layer.parameters()]


def workload(layer, n):
    """Task-owned per-rank work and weight counts for one dense block."""
    width = 5376
    local_heads = 28 * 128
    flops = (
        2 * n * (4 * width * local_heads + 3 * width * 7168)
        + 4 * n * n * local_heads
        + 2 * 2688 * 48384
    )
    weight_bytes = sum(t.numel() * t.element_size() for t in layer.parameters())
    return dict(weight_bytes=weight_bytes, flops=flops)


def eligible(rel, cosine):
    return 0 <= rel <= 0.02 and 0.9998 <= cosine <= 1.00001


class Engine:
    def __init__(self, args, tools, epoch):
        self.rank = dist.get_rank()
        self.tools = tools
        self.study = tools.study(
            epoch=epoch,
            binding=args.binding,
            activate=tools.activate,
            rank=self.rank,
            gather=gather,
            world_size=2,
        )
        self.args = args
        self.ev = load_evaluator(args.omni)
        self.loader = self.ev.module("frozen_loader", self.ev.RUNTIME / "inputs.py")
        self.ref = self.ev.module("frozen_base", self.ev.RUNTIME / "blocks.py").block
        started = time.monotonic()
        with torch.no_grad():
            self.layers = self.loader.load(args.model, self.rank, 2, 50)
        self.guard = versions(self.layers)
        self.backend = type(self.layers[0].attn.attention.attention).__name__
        if self.backend != "CuDNNAttentionImpl":
            raise RuntimeError("unexpected attention backend")
        self.load_s = time.monotonic() - started
        self.probe = self.loader.inputs(128, 2026)
        self.gold = golden.reference(self.probe, self.layers[0])
        self.probe_ref = self.ref(*self.probe, self.layers[0])
        self.startup = dict(
            load_s=self.load_s,
            backend=self.backend,
            rank=self.rank,
            reference_fp32=golden.errors(self.gold, self.probe_ref),
        )
        # Compute pristine references before the first candidate is even imported.
        self.expected = {}
        for n in self.ev.SIZES:
            for i in range(2):
                data = self.loader.inputs(n, 1101 + n + i)
                self.expected[n, i] = self.ev.forward(self.ref, data, self.layers).clone()
        self.diagnostic = None
        if args.profile or args.block_layer is not None:
            self.prepare_block(args.block_layer or 0, args.block_size)
        torch.cuda.synchronize()

    def prepare_block(self, index, size):
        data = self.loader.inputs(size, 1101)
        # Resolve the true input to the requested layer once, using only the starter.
        x = self.ev.forward(self.ref, data, self.layers[:index])
        inputs = (x.clone(), *data[1:])
        layer = self.layers[index]
        self.diagnostic = inputs, layer, self.ref(*inputs, layer).clone()
        self.startup.update(block_layer=index, block_size=size)
        if self.args.profile:
            rates = self.tools.calibrate(torch)
            self.startup.update(self.profile_block(self.ref))
            active = self.startup.get("profile", {}).get("device_active_us")
            self.startup["roofline"] = self.tools.roofline(
                **workload(layer, size), **rates, measured_us=active
            )

    def profile_block(self, function, baseline=None):
        inputs, layer, _ = self.diagnostic
        args = tuple(t.clone() for t in inputs)
        try:
            return {
                "profile": self.tools.capture(
                    lambda: function(*args, layer), torch, baseline=baseline
                )
            }
        except (ValueError, RuntimeError) as error:
            return {"profile_error": type(error).__name__}

    def diagnostics(self, function):
        inputs, layer, expected = self.diagnostic
        facts = {"layer": self.startup["block_layer"], "size": self.startup["block_size"]}
        if self.args.block_layer is not None:
            facts["timing"] = self.tools.block_bench(
                self.ref,
                function,
                prepare=lambda: (*(t.clone() for t in inputs), layer),
                check=lambda out: eligible(*self.ev.error(expected, out)),
                guard=lambda args: tuple(t._version for t in args[:-1]),
                device=torch.cuda,
                barrier=dist.barrier,
                gather=gather,
                world_size=2,
            )
        if self.args.profile and facts.get("timing", {}).get("ok", True):
            facts["ranks"] = gather(self.profile_block(function, self.startup.get("profile")))
        return facts

    def evaluate(self, folder, request):
        src = folder / "candidate.py"
        signature = request["sha256"]

        def check_state():
            if src.is_symlink() or digest(src) != signature:
                raise RuntimeError("source binding failed")
            if versions(self.layers) != self.guard:
                raise RuntimeError("worker state changed; discard this process")

        @contextmanager
        def load():
            name = "h3_variant_" + request["job"].replace("-", "_")
            try:
                yield self.ev.module(name, src).block
            finally:
                sys.modules.pop(name, None)
                gc.collect()

        def report(rows):
            return dict(
                task="minimax-h3-dit-v1",
                upstream=self.ev.REVISION,
                layers=50,
                tp=2,
                backend=self.backend,
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                cuda=torch.version.cuda,
                candidate_sha256=signature,
                rows=rows,
                **self.ev.score(rows, 2),
            )

        only = request.get("block_only", False)
        if only and self.args.block_layer is None:
            raise ValueError("worker lacks a selected diagnostic block")
        return self.study.run(
            request,
            check_state=check_state,
            load=load,
            screen=lambda variant, emit: self.screen(variant, emit, only),
            report=None if only else report,
        )

    def screen(self, variant, emit, only):
        probe = variant.check(lambda fn: fn(*(t.clone() for t in self.probe), self.layers[0]))
        metrics = gather(golden.errors(self.gold, probe))
        rel, cos = self.ev.error(self.probe_ref, probe)
        facts = dict(
            witnesses=gather(variant.witness),
            fp32=metrics,
            rel_l2=rel if rel != float("inf") else None,
            cosine=cos if cos != -float("inf") else None,
        )
        reason = self.tools.fast_gate(
            [("block_gate", lambda: eligible(rel, cos))], gather=gather, world_size=2
        )
        if not reason and self.diagnostic is not None:
            facts["diagnostic"] = self.diagnostics(variant.function)
        emit("block_gate", **facts)
        if reason:
            return reason, []

        if only:
            diagnostic = facts["diagnostic"]
            if not diagnostic["timing"]["ok"]:
                return "block_validation", []
            return None, diagnostic

        def compare(n, i, reference, proposed):
            pristine = self.expected[n, i]
            if not all(gather(torch.equal(reference, pristine))):
                raise RuntimeError("resident reference changed")
            error, cosine = self.ev.error(pristine, proposed)
            return eligible(error, cosine), dict(rel_l2=error, cosine=cosine)

        result = self.tools.paired_sweep(
            self.ref,
            variant.function,
            sizes=self.ev.SIZES,
            pairs=2,
            seed=1101,
            warmup=lambda fn, n, seed: self.ev.forward(
                fn, self.loader.inputs(n, seed), self.layers
            ),
            measure=lambda fn, n, seed: self.ev.measure(
                fn, self.loader.inputs(n, seed), self.layers
            ),
            compare=compare,
            emit=emit,
        )
        torch.cuda.synchronize()
        return result


def load_evaluator(root):
    verify_source(root)
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "tasks/minimax-h3-dit/tests"))
    import evaluate

    evaluate.source()
    return evaluate


def run(tools):
    parser = argparse.ArgumentParser()
    for name in ("omni", "model", "queue"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--binding", required=True)
    parser.add_argument("--idle", required=True, type=int)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--block-layer", type=int, choices=range(50))
    parser.add_argument("--block-size", type=int, default=1024)
    args = parser.parse_args()
    queue = args.queue
    private_queue(queue)
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    from vllm_omni.diffusion.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )

    init_distributed_environment(world_size=2, rank=rank, local_rank=rank, backend="nccl")
    initialize_model_parallel(tensor_parallel_size=2, sequence_parallel_size=1, backend="nccl")
    with torch.no_grad():
        epoch = gather(uuid4().hex)[0]
        engine = Engine(args, tools, epoch)
        ranks = gather(engine.startup)
        if rank == 0:
            ready = dict(epoch=epoch, binding=args.binding, ranks=ranks)
            write(queue / "startup.json", ready)
            write(queue / "ready.json", ready)

        def validate(folder, request):
            candidate = folder / "candidate.py"
            if not all(
                gather(not candidate.is_symlink() and digest(candidate) == request["sha256"])
            ):
                raise RuntimeError("candidate differs on a rank")
            from omni_rsi_bench.host import lint

            lint(candidate.read_text(encoding="utf-8"))

        tools.serve_jobs(
            queue,
            rank=rank,
            idle=args.idle,
            epoch=epoch,
            binding=args.binding,
            broadcast=dist.broadcast_object_list,
            check_directory=private_queue,
            read_request=lambda folder: read(folder / "request.json"),
            validate=validate,
            evaluate=engine.evaluate,
            publish=lambda folder, reply: write(folder / "reply.json", reply),
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    run(globals()["worker_tools"]())
