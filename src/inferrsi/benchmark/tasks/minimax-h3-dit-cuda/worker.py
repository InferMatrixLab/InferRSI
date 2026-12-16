"""Private TP2 worker for *reviewed* development variants. Never used for final."""

import argparse
import gc
import os
import re
import sys
import time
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


def roofline(layer, n):
    """Calibrate attainable GEMM and copy rates, outside the scoring path."""

    def rate(operation, work):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(3):
            operation()
        start.record()
        for _ in range(10):
            operation()
        end.record()
        end.synchronize()
        return 10 * work / (start.elapsed_time(end) * 1e-3)

    x = torch.ones((4096, 4096), device="cuda", dtype=torch.bfloat16)
    y = torch.empty_like(x)
    compute = rate(lambda: torch.mm(x, x, out=y), 2 * 4096**3)
    a = torch.zeros(128 * 1024**2, device="cuda", dtype=torch.uint8)
    b = torch.empty_like(a)
    bandwidth = rate(lambda: b.copy_(a), 2 * a.numel())
    width = 5376
    local_heads = 28 * 128
    flops = (
        2 * n * (4 * width * local_heads + 3 * width * 7168)
        + 4 * n * n * local_heads
        + 2 * 2688 * 48384
    )
    weight_bytes = sum(t.numel() * t.element_size() for t in layer.parameters())
    return dict(
        gemm_tflops=compute / 1e12,
        copy_tbps=bandwidth / 1e12,
        weight_bytes=weight_bytes,
        flops=flops,
        ideal_us=1e6 * max(flops / compute, weight_bytes / bandwidth),
    )


class Engine:
    def __init__(self, args, tools):
        self.rank = dist.get_rank()
        self.activate, capture = tools
        self.args = args
        self.ev = load_evaluator(args.omni)
        self.loader = self.ev.module("frozen_loader", self.ev.RUNTIME / "inputs.py")
        self.ref = self.ev.module("frozen_base", self.ev.RUNTIME / "blocks.py").block
        self.cache = {}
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
        if args.profile:
            profile_data = self.loader.inputs(1024, 1101)

            def call():
                self.ref(*profile_data, self.layers[0])

            call()
            torch.cuda.synchronize()
            self.startup["roofline"] = roofline(self.layers[0], 1024)
            try:
                self.startup["profile"] = capture(call, torch)
            except (ValueError, RuntimeError) as error:
                self.startup["profile_error"] = type(error).__name__
        torch.cuda.synchronize()

    def evaluate(self, folder, request):
        src = folder / "candidate.py"
        signature = request["sha256"]
        if src.is_symlink() or digest(src) != signature:
            raise RuntimeError("source binding failed")
        events = []

        def emit(event, **facts):
            events.append({"event": event, **facts})

        if versions(self.layers) != self.guard:
            raise RuntimeError("worker state changed before dispatch")
        if signature in self.cache:
            emit("result_reused", origin=self.cache[signature]["request"]["job"])
            return {**self.cache[signature], "request": request, "events": events}
        name = "h3_variant_" + request["job"].replace("-", "_")
        try:
            candidate = self.ev.module(name, src).block
            if digest(src) != signature:
                raise RuntimeError("source changed while importing")
            with self.activate(candidate, signature, self.rank) as variant:
                probe = variant.check(
                    lambda fn: fn(*(t.clone() for t in self.probe), self.layers[0])
                )
                metrics = gather(golden.errors(self.gold, probe))
                rel, cos = self.ev.error(self.probe_ref, probe)
                emit(
                    "block_gate",
                    witnesses=gather(variant.witness),
                    fp32=metrics,
                    rel_l2=rel if rel != float("inf") else None,
                    cosine=cos if cos != -float("inf") else None,
                )
                rows = []
                reason = "block_gate"
                if rel <= 0.02 and cos >= 0.9998:
                    reason = self.sweep(variant.function, rows, emit)
                torch.cuda.synchronize()
            if versions(self.layers) != self.guard or digest(src) != signature:
                raise RuntimeError("worker state changed; discard this process")
            rollback = gather(variant.restored)
            if not all(rollback):
                raise RuntimeError("failed to restore all ranks")
            emit("rollback", ranks=rollback)
        finally:
            sys.modules.pop(name, None)
            gc.collect()
        response = dict(request=request, events=events, reason=reason)
        if reason is None:
            response["report"] = dict(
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
            self.cache[signature] = response
        return response

    def sweep(self, fn, rows, emit):
        for n in self.ev.SIZES:
            for func in (self.ref, fn):
                self.ev.forward(func, self.loader.inputs(n, 1101 + n - 1), self.layers)
            for i, order in enumerate(("AB", "BA")):
                seed = 1101 + n + i
                result = {}
                for key in order:
                    result[key] = self.ev.measure(
                        self.ref if key == "A" else fn, self.loader.inputs(n, seed), self.layers
                    )
                if not all(gather(torch.equal(result["A"][0], self.expected[n, i]))):
                    raise RuntimeError("resident reference changed")
                rel, cos = self.ev.error(self.expected[n, i], result["B"][0])
                row = dict(
                    n=n,
                    trial=i,
                    order=order,
                    seed=seed,
                    baseline_ms=result["A"][1],
                    candidate_ms=result["B"][1],
                    rel_l2=rel,
                    cosine=cos,
                )
                if not (rel <= 0.02 and cos >= 0.9998):
                    emit("numerical_gate", size=n, trial=i)
                    return "numerical_gate"
                rows.append(row)
            emit("sweep_size", size=n, pairs=2)
        return None


def load_evaluator(root):
    verify_source(root)
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "tasks/minimax-h3-dit/tests"))
    import evaluate

    evaluate.source()
    return evaluate


def next_job(queue, seen, idle):
    deadline = time.monotonic() + idle
    while time.monotonic() < deadline and not (queue / "stop").exists():
        for path in sorted(queue.iterdir()):
            if path.name not in seen and re.fullmatch(r"[0-9]+-[0-9a-f]{32}", path.name):
                private_queue(path)
                return path.name
        time.sleep(0.05)
    return None


def wait_for_job(queue, seen, idle, rank):
    """Keep all ranks responsive while rank zero waits for a long model call."""
    deadline = time.monotonic() + idle
    while True:
        message = [None]
        if rank == 0:
            pending = next_job(queue, seen, min(5.0, deadline - time.monotonic()))
            if pending is None and time.monotonic() < deadline and not (queue / "stop").exists():
                # Empty strings are heartbeats. Only None ends the worker.
                pending = ""
            message[0] = pending
        dist.broadcast_object_list(message, src=0)
        if message[0] != "":
            return message[0]


def run(tools):
    parser = argparse.ArgumentParser()
    for name in ("omni", "model", "queue"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--binding", required=True)
    parser.add_argument("--idle", required=True, type=int)
    parser.add_argument("--profile", action="store_true")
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
        engine = Engine(args, tools)
        ranks = gather(engine.startup)
        epoch = gather(uuid4().hex)[0]
        if rank == 0:
            ready = dict(epoch=epoch, binding=args.binding, ranks=ranks)
            write(queue / "startup.json", ready)
            write(queue / "ready.json", ready)
        seen = set()
        while True:
            job = wait_for_job(queue, seen, args.idle, rank)
            if job is None:
                break
            seen.add(job)
            folder = queue / job
            req = read(folder / "request.json")
            if req["job"] != job or req["binding"] != args.binding or req["epoch"] != epoch:
                raise RuntimeError("stale queue request")
            if not all(gather(digest(folder / "candidate.py") == req["sha256"])):
                raise RuntimeError("candidate differs on a rank")
            from omni_rsi_bench.host import lint

            lint((folder / "candidate.py").read_text(encoding="utf-8"))
            start = time.monotonic()
            response = engine.evaluate(folder, req)
            if rank == 0:
                response["events"].append(
                    dict(event="resident_job", elapsed_s=time.monotonic() - start)
                )
                write(folder / "reply.json", response)
    dist.destroy_process_group()


if __name__ == "__main__":
    run(globals()["worker_tools"]())
