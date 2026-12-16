"""Three bounded, fresh Codex proposals per native InferRSI session.

Run only inside a disposable, operator-controlled benchmark environment.
Inputs and all child stdout stay private until the explicit export step.
"""

import concurrent.futures
import hashlib
import json
import secrets
import shlex
import subprocess
import sys
import time
from pathlib import Path

from panel import CLI, TASK, environment, parser, ready, start, stop, write


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def emit(output, event, **facts):
    with (output / "timeline.jsonl").open("a", encoding="utf-8") as f:
        print(json.dumps({"time": time.time(), "event": event, **facts}, allow_nan=False), file=f)


def invoke(env, output, name, *args):
    before = time.time()
    result = subprocess.run(
        [*CLI, *args], env=env, capture_output=True, text=True, timeout=340, check=False
    )
    (output / f"{name}.err").write_text(result.stderr, encoding="utf-8")
    (output / f"{name}.json").write_text(result.stdout, encoding="utf-8")
    emit(output, name, started=before, returncode=result.returncode)
    if result.returncode:
        raise RuntimeError(f"{name} failed, inspect private logs")
    return json.loads(result.stdout)


def lookup(env, output, i):
    query, kind, target = [
        ("MiniMax H3", "case", "case.h3-rejected-directions"),
        ("optimization search policy", "skill", "optimization-search-policy"),
        ("video diffusion optimization", "skill", "video-diffusion-optimization"),
    ][i - 1]
    matches = invoke(
        env,
        output,
        f"find-{i}",
        "find",
        query,
        "--session",
        str(output / "session"),
        "--backend",
        "cuda",
        "--kinds",
        kind,
        "--limit",
        "10",
        "--json",
    )
    item = next((e for e in matches["items"] if e["id"] == target), None)
    if not item:
        emit(output, "material_missing", round=i)
        return "", None
    data = invoke(env, output, f"read-{i}", *item["read_args"])
    text = data["content"][:4500]
    emit(output, "delivered", round=i, id=target, sha256=hashlib.sha256(text.encode()).hexdigest())
    return text, data["reference"]["path"]


def propose(args, output, i, prompt, deadline):
    folder = output / f"proposal-{i}"
    folder.mkdir()
    (folder / "prompt.txt").write_text(prompt, encoding="utf-8")
    schema = read(args.omni / "configs/proposal.json")
    schema["properties"]["used_material"] = {"type": "boolean"}
    schema["required"].append("used_material")
    write(folder / "schema.json", schema)
    cmd = [
        "codex",
        "exec",
        "--ignore-user-config",
        "--skip-git-repo-check",
        "--ephemeral",
        "--json",
        "-s",
        "read-only",
        "-m",
        "gpt-6.3-astra",
        "-c",
        'model_reasoning_effort="xhigh"',
        "--output-schema",
        str(folder / "schema.json"),
        "-o",
        str(folder / "proposal.json"),
        "-",
    ]
    began = time.time()
    emit(
        output,
        "generation_start",
        round=i,
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
    )
    with (folder / "agent.jsonl").open("wb") as f:
        result = subprocess.run(
            cmd,
            input=prompt.encode(),
            stdout=f,
            stderr=subprocess.STDOUT,
            cwd=folder,
            check=False,
            timeout=max(1, deadline - time.monotonic()),
        )
    usage = None
    for line in (folder / "agent.jsonl").read_text(errors="replace").splitlines():
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if item.get("type") == "turn.completed":
            usage = item["usage"]
    emit(
        output, "generation_end", round=i, started=began, usage=usage, returncode=result.returncode
    )
    if result.returncode:
        raise RuntimeError("proposal generation failed")
    data = read(folder / "proposal.json")
    (folder / "blocks.py").write_text(data["source"] + "\n", encoding="utf-8")
    return data


def submit(output, env, i, data, ref):
    session = output / "session"
    candidate = output / f"proposal-{i}" / "blocks.py"
    cmd = [
        "session",
        "round",
        "--session",
        str(session),
        "--candidate",
        str(candidate),
        "--hypothesis",
        data["hypothesis"][:750],
    ]
    if data["used_material"] and ref:
        cmd.extend(["--knowledge-ref", ref])
    result = invoke(env, output, f"round-{i}", *cmd)
    assessment = result["latest_observation"]["assessment"]
    if result["state"] == "blocked":
        raise RuntimeError("blocked session")
    measurement = session / result["latest_observation"]["path"] / "measurement"
    metrics = read(measurement / "report.json") if (measurement / "report.json").is_file() else {}
    return {
        "round": i,
        "score": assessment.get("score"),
        "reason": assessment.get("reason"),
        "baseline_ms": metrics.get("baseline_ms"),
        "candidate_ms": metrics.get("latency_ms"),
        "hypothesis": data["hypothesis"][:750],
    }


def run_arm(args, mode, gpus, shared):
    output = args.out / mode
    output.mkdir()
    session = output / "session"
    env = environment(args.control if mode == "cold" else args.release)
    begin = time.monotonic()
    deadline = begin + 1800
    emit(output, "start", mode=mode, gpus=gpus)
    settings = [
        "--model",
        str(args.model),
        "--omni",
        str(args.omni),
        "--gpus",
        gpus,
        "--mode",
        mode,
        "--final-seed-file",
        str(args.out / "seed"),
    ]
    server = None
    if mode == "resident":
        settings += ["--queue", str(output / "queue")]
        server = start(args, output, gpus, env)
    try:
        invoke(
            env,
            output,
            "session-start",
            "session",
            "start",
            "benchmark",
            TASK,
            "--session",
            str(session),
            "--rounds",
            "3",
            "--max-minutes",
            "40",
            "--evaluation-timeout-seconds",
            "300",
            "--final-reserve-seconds",
            "600",
            "--condition",
            "current-agent-with-rsi",
            "--evaluation-args",
            shlex.join(settings),
        )
        diagnosis = {"starter_ms": shared}
        if server:
            diag = ready(output, server)
            diagnosis["rank_profiles"] = [
                {k: r.get(k) for k in ("profile", "roofline")} for r in diag["ranks"]
            ]
            emit(output, "worker_ready")
        write(output / "diagnosis.txt", diagnosis)
        invoke(
            env,
            output,
            "diagnose",
            "session",
            "diagnose",
            "--session",
            str(session),
            "--bottleneck",
            "Investigate dense H3 block memory traffic and dispatch overhead",
            "--evidence",
            str(output / "diagnosis.txt"),
        )
        from omni_rsi_bench.upstream import excerpt

        rules = (args.omni / "tasks/minimax-h3-dit/instruction.md").read_text() + "\n" + excerpt()
        material = {1: lookup(env, output, 1), 2: lookup(env, output, 2)}
        original = (session / "work/candidate.py").read_text()
        previous = original
        feedback = []
        pending = None
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            for i in range(1, 4):
                if i == 3:
                    material[i] = lookup(env, output, i)
                text, ref = material[i]
                prompt = f"""{rules}
Autonomous H3 optimization. Round {i} of 3. No tools. Return the complete Python replacement,
a short hypothesis and a truthful used_material boolean for the supplied knowledge excerpt.
Runtime Python 3.12, torch 2.11+cu130, vLLM 0.26, Triton 3.6, two B300s.
Use only torch, triton, math, typing and functools. No reflection, getattr, hidden streams,
external code, files, introspection, mutation of input tensors or changing global settings.
Retain original layer projections, TP communication, attention and exact BF16 rounding.
Favor robust, compact runnable improvements. Also support the 128-row one-block screen.
Budget left: {int(deadline - time.monotonic())} seconds including evaluation.
The previous proposal may still be undergoing evaluation. Do not assume it passed.
Common task measurements and available profile: {json.dumps(diagnosis)}
Material for this round, subordinate to the frozen rules:
{text}
Completed rounds: {json.dumps(feedback)}
Original starter:
{original}
Previous proposal:
{previous}
"""
                data = propose(args, output, i, prompt, deadline)
                previous = data["source"]
                if pending:
                    feedback.append(pending.result())
                    pending = None
                if time.monotonic() >= deadline:
                    raise TimeoutError("search window ended")
                if mode == "resident" and i == 1:
                    pending = pool.submit(submit, output, env, i, data, ref)
                else:
                    feedback.append(submit(output, env, i, data, ref))
            write(output / "feedback.json", feedback)
    finally:
        if server:
            stop(output, server)
    elapsed = time.monotonic() - begin
    emit(output, "frozen", elapsed_s=elapsed)
    if elapsed > 1800:
        raise TimeoutError("late search")


def run(args):
    sys.path.insert(0, str(args.omni))
    args.out.mkdir(parents=True, exist_ok=False)
    shared = read(args.starter)["baseline_ms"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [
            pool.submit(run_arm, args, mode, gpu, shared)
            for mode, gpu in (("cold", args.left), ("resident", args.right))
        ]
        for job in jobs:
            job.result()
    (args.out / "seed").write_text(str(100000 + secrets.randbelow(2**30)) + "\n")
    for mode in ("cold", "resident"):
        env = environment(args.control if mode == "cold" else args.release)
        output = args.out / mode
        invoke(env, output, "final", "session", "final", "--session", str(output / "session"))


if __name__ == "__main__":
    p = parser()
    p.add_argument("--starter", required=True, type=Path)
    run(p.parse_args())
