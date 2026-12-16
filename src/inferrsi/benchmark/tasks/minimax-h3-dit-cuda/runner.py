"""CPU entry and local, single-owner client for the frozen H3 protocol."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from uuid import uuid4

HERE = Path(__file__).resolve().parent
# Release data files. A checkout may include other workflows and ignored artifacts.
FROZEN = {
    "starter/runtime/inputs.py": (
        "dea4f22eadff17f50c71297db1ee012bf8a8dd54c525e2094850278766b38ef9"
    ),
    "starter/runtime/blocks.py": (
        "058e98cad72ad6390c8c1e2411d75e052c41dafaf793f6f9a3fb34033b68d12b"
    ),
    "starter/runtime/weights.json": (
        "eb062609574d96e65eac5a19621862474082774b6063aa2a342d4158bdd0d277"
    ),
    "omni_rsi_bench/__init__.py": (
        "30209766f02119c097de9348ce83bc14e3c4eb9dc9eae0a9f35af4c30caee3ec"
    ),
    "omni_rsi_bench/host.py": ("04fafe613c383486ec4505c5313efd52774a8ec890dec9f83f4a46af587ecc7b"),
    "omni_rsi_bench/score.py": ("4e0e42e7a7f1b69b191bfa13542e2ab15821171f5b9e303f1796a8b996f47a68"),
    "omni_rsi_bench/upstream.py": (
        "6560cef4399a81e62d942657a1c63cbbe384fe01f71a0edbb4f9a409f88cb8f2"
    ),
    "tasks/minimax-h3-dit/tests/evaluate.py": (
        "29bbf48e5e1e2a753c3101093cddb752220a358e05fcbacf4bc0c6c1fae65040"
    ),
}


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def write(file, value):
    tmp = file.with_name(uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(file)


def log(folder, event, **facts):
    with (folder / "trace.jsonl").open("a", encoding="utf-8") as stream:
        print(json.dumps(dict(event=event, at=time.time(), **facts), allow_nan=False), file=stream)


def verify_source(omni):
    for relative, expected in FROZEN.items():
        path = omni / relative
        if not path.is_file() or path.is_symlink() or digest(path) != expected:
            raise ValueError(f"changed Omni-RSI-Bench source: {relative}")


def binding(args):
    hashes = [digest(HERE / name) for name in ("runner.py", "worker.py", "golden.py")]
    parts = [str(args.model.resolve()), str(args.omni.resolve()), args.gpus, *hashes]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def private_queue(path):
    if (
        path.is_symlink()
        or not path.is_dir()
        or path.stat().st_mode & 0o077
        or path.stat().st_uid != os.getuid()
    ):
        raise ValueError("expected a private, owner-only queue directory")


def submit(args, src):
    queue = args.queue
    private_queue(queue)
    ready = read(queue / "ready.json")
    if ready["binding"] != binding(args):
        raise ValueError("worker task, device or model mismatch")
    job = f"{time.time_ns()}-{uuid4().hex}"
    stage = queue / f".{job}"
    stage.mkdir(mode=0o700)
    signature = digest(src)
    (stage / "candidate.py").write_bytes(src.read_bytes())
    request = dict(job=job, epoch=ready["epoch"], sha256=signature, binding=ready["binding"])
    if getattr(args, "block_only", False):
        if not all(rank.get("block_layer") is not None for rank in ready["ranks"]):
            raise ValueError("start the server with --block-layer first")
        request["block_only"] = True
    if getattr(args, "fresh", False):
        request["fresh"] = True
    write(stage / "request.json", request)
    target = queue / job
    stage.rename(target)
    log(args.out, "queued", **request)
    deadline = time.monotonic() + args.timeout
    while not (target / "reply.json").exists():
        if time.monotonic() > deadline or not (queue / "ready.json").exists():
            raise TimeoutError("resident worker unavailable or timed out")
        time.sleep(0.05)
    if time.monotonic() > deadline:
        raise TimeoutError("late resident reply")
    reply = read(target / "reply.json")
    if (
        read(queue / "ready.json") != ready
        or reply["request"] != request
        or digest(src) != signature
        or digest(target / "candidate.py") != signature
    ):
        raise ValueError("stale or misbound worker response")
    for item in reply["events"]:
        log(args.out, item["event"], **{k: v for k, v in item.items() if k != "event"})
    if reply.get("reason"):
        return reply["reason"]
    if request.get("block_only"):
        if "report" in reply or reply["diagnostic"]["timing"]["ok"] is not True:
            raise ValueError("invalid block diagnostic")
        write(args.out / "diagnostic.json", reply["diagnostic"])
        return None
    report = reply["report"]
    if report["candidate_sha256"] != signature:
        raise ValueError("mismatched measurement")
    reused = [item for item in reply["events"] if item["event"] == "result_reused"]
    if reused:
        proof = reply.get("origin")
        if (
            len(reused) != 1
            or request.get("fresh")
            or not proof
            or proof.get("request") != dict(request, job=reused[0]["origin"])
            or proof["request"]["job"] == job
            or proof.get("report") != report
        ):
            raise ValueError("unverified origin for result reuse")
        write(args.out / "reuse-origin.json", proof)
    write(args.out / "report.json", report)
    return None


def serve(args, host):
    queue = args.queue
    queue.mkdir(parents=True, mode=0o700, exist_ok=False)
    private_queue(queue)
    args.out.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        OMP_NUM_THREADS="4",
        PYTHONDONTWRITEBYTECODE="1",
        TRITON_CACHE_DIR=str(queue.parent / ".triton"),
    )
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=2",
        "--module",
        "inferrsi.apps.workflows.benchmark_worker",
        str(HERE / "worker.py"),
        "--omni",
        str(args.omni.resolve()),
        "--model",
        str(args.model.resolve()),
        "--queue",
        str(queue.resolve()),
        "--binding",
        binding(args),
        "--idle",
        str(args.idle),
    ]
    if args.profile:
        cmd.append("--profile")
    if getattr(args, "block_layer", None) is not None:
        cmd.extend(["--block-layer", str(args.block_layer), "--block-size", str(args.block_size)])
    with host.idle_pair(args.gpus, time.monotonic() + args.timeout) as pair:
        if pair != args.gpus:
            raise ValueError("dedicated resident requires the requested GPU pair")
        env["CUDA_VISIBLE_DEVICES"] = pair
        log(args.out, "leased", devices=pair)
        try:
            host.execute(cmd, args.out / "worker.log", args.timeout, env=env, cwd=args.out)
        finally:
            (queue / "ready.json").unlink(missing_ok=True)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "omni", "out", "candidate", "queue"):
        p.add_argument("--" + arg, type=Path)
    p.add_argument("--gpus")
    p.add_argument("--mode", choices=("cold", "resident"), default="cold")
    p.add_argument("--seed", type=int, default=1101)
    p.add_argument("--final", action="store_true")
    p.add_argument("--serve", action="store_true")
    p.add_argument("--stop", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument(
        "--block-only", action="store_true", help="time only the selected block without scoring"
    )
    p.add_argument("--fresh", action="store_true", help="bypass public result reuse")
    p.add_argument("--block-layer", type=int, help="also time this zero-based block in isolation")
    p.add_argument("--block-size", type=int, choices=(128, 1024, 4096, 8192, 16384))
    p.add_argument("--idle", type=int, default=600)
    p.add_argument("--timeout", type=int, default=3600)
    args = p.parse_args(argv)
    if args.stop:
        if not args.queue:
            p.error("provide --queue")
        private_queue(args.queue)
        (args.queue / "stop").touch(exist_ok=False)
        return 0
    if not all((args.model, args.omni, args.out, args.gpus)):
        p.error("provide --model, --omni, --out and --gpus")
    if (args.serve or args.mode == "resident") and not args.queue:
        p.error("resident execution requires --queue")
    if args.final and (args.serve or args.mode != "cold" or args.seed < 100000):
        p.error("final requires an independent cold invocation and a new seed")
    if not args.final and args.seed != 1101:
        p.error("public seed is fixed")
    if args.profile and not args.serve:
        p.error("--profile is a worker startup option")
    if args.block_only and (args.mode != "resident" or args.serve or args.final):
        p.error("--block-only requires a resident client")
    if args.fresh and (args.mode != "resident" or args.serve):
        p.error("--fresh requires a resident screen")
    if args.block_layer is not None and (not args.serve or not 0 <= args.block_layer < 50):
        p.error("--block-layer requires --serve and an index from 0 through 49")
    if args.block_size and args.block_layer is None:
        p.error("--block-size requires --block-layer")
    args.block_size = args.block_size or 1024
    if args.timeout <= 0 or args.idle <= 0:
        p.error("invalid timeout")
    verify_source(args.omni)
    sys.path.insert(0, str(args.omni.resolve()))
    from omni_rsi_bench import host

    if args.serve:
        return serve(args, host)
    if not args.candidate:
        p.error("provide --candidate")
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(
        (args.out / x).exists()
        for x in (
            "trace.jsonl",
            "diagnostic.json",
            "report.json",
            "rejection.json",
            "candidate.py",
            "reuse-origin.json",
        )
    ):
        raise FileExistsError("refusing to overwrite trial")
    src = args.out / "candidate.py"
    with src.open("xb") as stream:
        stream.write(args.candidate.read_bytes())
    signature = digest(src)
    facts = dict(candidate_sha256=signature, mode=args.mode, seed=args.seed, final=args.final)
    log(args.out, "snapshot", **facts)
    reason = None
    try:
        host.lint(src.read_text(encoding="utf-8"))
    except (ValueError, SyntaxError, UnicodeError):
        reason = "static_rejection"
    if not reason:
        log(args.out, "static_pass")
        if args.mode == "cold":
            log(args.out, "cold_start")
            try:
                host.measure(
                    args,
                    src,
                    args.out,
                    seed=args.seed,
                    repeats=6 if args.final else 2,
                    timeout=args.timeout,
                )
            except RuntimeError:
                worker = args.out / "worker.log"
                if (
                    not worker.exists()
                    or "ValueError: numerical gate failed" not in worker.read_text(errors="replace")
                ):
                    raise
                reason = "numerical_gate"
        else:
            reason = submit(args, src)
    if digest(src) != signature or digest(args.candidate) != signature:
        raise ValueError("candidate changed")
    if reason:
        write(args.out / "rejection.json", dict(candidate_sha256=signature, reason=reason))
    log(
        args.out,
        "rejected" if reason else ("diagnostic" if args.block_only else "completed"),
        **facts,
        reason=reason,
        elapsed_s=time.monotonic() - start,
    )
    if not reason:
        if args.block_only:
            print(json.dumps(read(args.out / "diagnostic.json")["timing"]))
        else:
            print(json.dumps({"score": read(args.out / "report.json")["score"], **facts}))
    return 2 if reason else 0


if __name__ == "__main__":
    raise SystemExit(main())
