"""Extra hidden-length diagnostic for a reviewed frozen block file.

Invoke each source in its own TP2 subprocess. Only the per-rank receipts leave
the worker. Never submit a reference receipt to a search or use it to select.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


def produce(args):
    import torch
    import torch.distributed as dist
    from vllm_omni.diffusion.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )

    sys.path.insert(0, str(args.omni))
    sys.path.insert(0, str(args.omni / "tasks/minimax-h3-dit/tests"))
    import evaluate
    from omni_rsi_bench.host import lint

    evaluate.source()
    lint(args.candidate.read_text(encoding="utf-8"))
    sha = hashlib.sha256(args.candidate.read_bytes()).hexdigest()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    init_distributed_environment(world_size=2, rank=rank, local_rank=rank, backend="nccl")
    initialize_model_parallel(tensor_parallel_size=2, sequence_parallel_size=1, backend="nccl")
    loader = evaluate.module("audit_loader", evaluate.RUNTIME / "inputs.py")
    fn = evaluate.module("audit_block", args.candidate).block
    results = []
    with torch.inference_mode():
        layers = loader.load(args.model, rank, 2, 50)
        for length in args.lengths:
            x, *rest = loader.inputs(length, args.seed + length)
            fn(x.clone(), *rest, layers[0])
            torch.cuda.synchronize()
            for i, layer in enumerate(layers):
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                x = fn(x, *rest, layer)
                end.record()
                torch.cuda.synchronize()
                elapsed = start.elapsed_time(end)
                if (
                    x.shape != (length, 5376)
                    or x.dtype != torch.bfloat16
                    or not torch.isfinite(x).all()
                ):
                    raise ValueError("invalid intermediate")
                tensor = x.contiguous().view(torch.uint8).cpu().numpy()
                results.append(
                    {
                        "length": length,
                        "layer": i,
                        "ms": elapsed,
                        "sha256": hashlib.sha256(tensor).hexdigest(),
                    }
                )
    if hashlib.sha256(args.candidate.read_bytes()).hexdigest() != sha:
        raise ValueError("source changed")
    receipt = {
        "source": sha,
        "seed": args.seed,
        "lengths": args.lengths,
        "rank": rank,
        "observations": results,
    }
    with (args.out / f"rank-{rank}.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, allow_nan=False)
    dist.destroy_process_group()


def compare(reference, candidate):
    def read(folder, rank):
        row = json.loads((folder / f"rank-{rank}.json").read_text(encoding="utf-8"))
        if row["rank"] != rank:
            raise ValueError("rank mismatch")
        return row

    matches, first_difference = 0, None
    ref0 = read(reference, 0)
    source = read(candidate, 0)["source"]
    expected = [(n, i) for n in ref0["lengths"] for i in range(50)]
    if not expected or len(expected) != len(set(expected)):
        raise ValueError("empty or duplicate inputs")
    for rank in (0, 1):
        ref, test = read(reference, rank), read(candidate, rank)
        for row in (ref, test):
            if (
                row["seed"] != ref0["seed"]
                or row["lengths"] != ref0["lengths"]
                or [(r["length"], r["layer"]) for r in row["observations"]] != expected
            ):
                raise ValueError("incomplete or mismatched input")
        if ref["source"] != ref0["source"] or test["source"] != source:
            raise ValueError("inconsistent sources across ranks")
        for a, b in zip(ref["observations"], test["observations"]):
            if a["sha256"] == b["sha256"]:
                matches += 1
            elif first_difference is None:
                first_difference = {"rank": rank, "length": a["length"], "layer": a["layer"]}
    return {
        "source": source,
        "reference": ref0["source"],
        "matches": matches,
        "total": 2 * len(expected),
        "seed": ref0["seed"],
        "lengths": ref0["lengths"],
        "first_difference": first_difference,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="action")
    run = sub.add_parser("produce")
    for key in ("omni", "candidate", "model", "out"):
        run.add_argument("--" + key, type=Path, required=True)
    run.add_argument("--seed", type=int, required=True)
    run.add_argument("--lengths", type=int, nargs="+", required=True)
    check = sub.add_parser("compare")
    check.add_argument("reference", type=Path)
    check.add_argument("candidate", type=Path)
    ns = parser.parse_args()
    if ns.action == "produce":
        ns.out.mkdir(parents=True, exist_ok=True)
        produce(ns)
    else:
        print(json.dumps(compare(ns.reference, ns.candidate), indent=2))
