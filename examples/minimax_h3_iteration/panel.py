"""Fixed replay of reviewed sources. Run on a dedicated CUDA host under the frozen plan."""

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

TASK = "minimax-h3-dit-cuda"
CLI = [sys.executable, "-B", "-m", "inferrsi"]


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def environment(tree):
    return dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(tree / "src"), os.environ.get("PYTHONPATH", "")]),
        PYTHONDONTWRITEBYTECODE="1",
        VLLM_NO_USAGE_STATS="1",
        HF_HUB_OFFLINE="1",
    )


def start(args, output, gpu, env):
    queue = output / "queue"
    cmd = [
        *CLI,
        "benchmarks",
        "run",
        TASK,
        "--serve",
        "--profile",
        "--gpus",
        gpu,
        "--model",
        str(args.model),
        "--omni",
        str(args.omni),
        "--queue",
        str(queue),
        "--out",
        str(output / "worker"),
        "--idle",
        "1200",
        "--timeout",
        "3000",
    ]
    with (output / "server.log").open("wb") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    return proc


def ready(output, proc):
    deadline = time.monotonic() + 300
    while not (output / "queue/ready.json").exists():
        if proc.poll() is not None or time.monotonic() >= deadline:
            stop(output, proc)
            raise RuntimeError("resident did not become ready")
        time.sleep(0.1)
    return json.loads((output / "queue/ready.json").read_text())


def stop(output, proc):
    if (output / "queue").is_dir():
        (output / "queue/stop").touch()
    if proc.wait(timeout=90) != 0:
        raise RuntimeError("worker did not exit cleanly")


def evaluate(args, output, env, mode, gpu, label, src, seed=None):
    folder = output / label
    cmd = [
        *CLI,
        "benchmarks",
        "run",
        TASK,
        "--candidate",
        str(src),
        "--model",
        str(args.model),
        "--omni",
        str(args.omni),
        "--gpus",
        gpu,
        "--mode",
        mode,
        "--out",
        str(folder),
        "--timeout",
        "300",
    ]
    if mode == "resident":
        cmd += ["--queue", str(output / "queue")]
    if seed is not None:
        cmd += ["--seed", str(seed), "--final"]
    began = time.time()
    with (output / f"{label}.log").open("wb") as log:
        process = subprocess.run(
            cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=330, check=False
        )
    end = time.time()
    if process.returncode not in (0, 2) or not (folder / "trace.jsonl").is_file():
        raise RuntimeError(f"{mode} {label} infrastructure failure")
    rejected = process.returncode == 2
    result = json.loads((folder / ("rejection.json" if rejected else "report.json")).read_text())
    row = {
        "label": label,
        "start": began,
        "end": end,
        "elapsed_s": end - began,
        "sha256": result["candidate_sha256"],
        "score": result.get("score"),
        "rejection": result.get("reason"),
    }
    write(folder / "outcome.json", row)
    return row


def variants(omni, directory):
    directory.mkdir()
    starter = omni / "starter/runtime/blocks.py"
    invalid = directory / "forbidden.py"
    invalid.write_text("import os\n" + starter.read_text())
    wrong = directory / "wrong.py"
    wrong.write_text("def block(x, *args):\n    return x * 0\n")
    partial = directory / "partial.py"
    partial.write_text(
        starter.read_text().replace(
            "    return layer(", "    if len(x)!=128:\n        return x * 0\n    return layer("
        )
    )
    arms = omni / "evidence/pilot"
    return [
        ("starter", starter),
        ("forbidden", invalid),
        ("wrong", wrong),
        ("partial", partial),
        ("patch-a", arms / "astra/blocks.py"),
        ("patch-b", arms / "inferrsi/blocks.py"),
        ("duplicate", arms / "inferrsi/blocks.py"),
    ]


def visit(args, folder, entries, mode, gpu):
    output = folder / mode
    output.mkdir()
    env = environment(args.control if mode == "cold" else args.release)
    begin = time.time()
    server = None
    if mode == "resident":
        server = start(args, output, gpu, env)
        ready(output, server)
    started = time.time()

    def call(item):
        return evaluate(args, output, env, mode, gpu, *item)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2 if server else 1) as clients:
            results = list(clients.map(call, entries[:-1]))
            results.append(call(entries[-1]))
    finally:
        if server:
            stop(output, server)
    end = time.time()
    result = dict(
        mode=mode,
        gpus=gpu,
        start=begin,
        ready=started,
        end=end,
        wall_s=end - begin,
        attempts=results,
    )
    write(output / "panel.json", result)
    print(mode, gpu, end - begin, flush=True)
    return result


def run(args):
    import secrets

    args.out.mkdir(parents=True, exist_ok=False)
    entries = variants(args.omni, args.out / "sources")
    for n, pairs in enumerate(((args.left, args.right), (args.right, args.left)), 1):
        folder = args.out / f"visit-{n}"
        folder.mkdir()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            pending = [
                executor.submit(visit, args, folder, entries, mode, gpu)
                for mode, gpu in zip(("cold", "resident"), pairs)
            ]
            both = [job.result() for job in pending]
        seed = 100000 + secrets.randbelow(2**30)
        for result in both if n == 1 else reversed(both):
            winner = max(
                (r for r in result["attempts"] if r["score"] is not None), key=lambda r: r["score"]
            )
            path = folder / result["mode"]
            replay = evaluate(
                args,
                path,
                environment(args.release),
                "cold",
                pairs[0],
                "final",
                path / winner["label"] / "candidate.py",
                seed,
            )
            write(path / "selected.json", dict(selected=winner["label"], seed=seed, final=replay))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "omni", "control", "release", "out"):
        p.add_argument("--" + arg, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--left", required=True)
    p.add_argument("--right", required=True)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
