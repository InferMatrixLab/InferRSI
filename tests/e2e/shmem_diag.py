"""Probe Omni SHMEM barriers and Ulysses exchanges on four ranks without weights."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from datetime import timedelta
from importlib import import_module, metadata
from pathlib import Path

OMNI = Path("/workspace/vllm-omni")
MODES = {"off": (), "combined": ("CPU", "NPU"), "cpu": ("CPU",), "npu": ("NPU",)}
RANKS = 4


def run_probe(workspace, profiler, sync, log, exchange):
    def burst(label, count):
        workspace._check_stream()
        log(label + ".enter")
        for _ in range(count):
            workspace._fence()
        log(label + ".submitted")
        sync()
        log(label + ".done")

    burst("warmup", 1)
    warmup = exchange("warmup", 0)
    sync()
    if profiler is not None:
        log("profiler.start")
        profiler.start()
        log("profiler.active")
    burst("async", 32)
    batches = [exchange(f"round{i}", (i + 1) % 3) for i in range(4)]
    log("exchange.submitted")
    sync()
    log("exchange.done")
    if profiler is not None:
        log("profiler.save")
        profiler.step()
        profiler.stop()
        log("profiler.stopped")
    burst("after", 1)
    log("closing")
    workspace.close()
    return [warmup, *batches]


def inputs(torch, device, rank):
    # All ranks independently reconstruct the expected head slice from each sender.
    def sample(sender):
        generator = torch.Generator().manual_seed(1000 + sender)
        return torch.randn(3, 1, 128, 16, 128, generator=generator).to(torch.bfloat16)

    local = sample(rank)
    expected = torch.cat([sample(i).chunk(RANKS, dim=3)[rank] for i in range(RANKS)], dim=2)
    return local, expected, tuple(t.to(device) for t in local.unbind())


def check_exchange(torch, batches, local, expected):
    for index, (forward, reverse) in enumerate(batches):
        checks = (("forward", forward, expected), ("reverse", reverse, local))
        for label, actual, reference in checks:
            if len(actual) != 3:
                raise ValueError(f"{label} must return Q, K and V")
            for i, (name, tensor) in enumerate(zip("QKV", actual, strict=True)):
                target = reference[(i + index) % 3]
                if tensor.dtype != target.dtype or not torch.equal(tensor.cpu(), target):
                    raise ValueError(f"Exchange {index} {label} {name} mismatch")


def trace_counts(path, activities):
    data = json.loads(path.read_bytes())
    events = data["traceEvents"] if isinstance(data, dict) else data
    devices = {e["pid"] for e in events if e.get("name") == "process_name"
               and "ascend hardware" in e.get("args", {}).get("name", "").lower()}
    counts = {"CPU": 0, "NPU": 0}
    for event in events:
        if event.get("ph") != "X" or not float(event.get("dur", 0)) > 0:
            continue
        if event.get("pid") in devices or event.get("cat") == "kernel":
            counts["NPU"] += 1
        elif event.get("name", "").startswith("aten::"):
            counts["CPU"] += 1
    if any(not counts[name] for name in activities):
        raise ValueError(f"Missing timed events for {activities}: {counts}")
    return counts


def worker(mode, output):
    rank = int(os.environ["LOCAL_RANK"])
    path = output / f"{mode}-rank{rank}.jsonl"

    def log(event, **fields):
        record = dict(mode=mode, rank=rank, pid=os.getpid(), ts=time.time(), event=event, **fields)
        with path.open("a", encoding="utf-8") as stream:
            print(json.dumps(record), file=stream, flush=True)

    log("starting")
    try:
        sys.path.insert(0, str(OMNI))
        import torch
        import torch.distributed as dist
        import torch_npu

        torch.npu.set_device(rank)
        log("hccl.init", device=torch.npu.current_device(), model=torch.npu.get_device_name(rank))
        dist.init_process_group("hccl", timeout=timedelta(seconds=120))
        if dist.get_world_size() != RANKS or dist.get_rank() != rank:
            raise RuntimeError("Expected four local ranks")
        source, = (OMNI / "vllm_omni").rglob("ulysses_symmetric_memory_npu.py")
        module = import_module(".".join(source.relative_to(OMNI).with_suffix("").parts))
        log("shmem.init", module=module.__name__)
        workspace = module.NPUUlyssesSymmetricMemory(4 * 1024 * 1024)
        local, expected, qkv = inputs(torch, workspace.device, rank)
        trace = Path.cwd() / f"rank{rank}.json"
        profiler = None
        if MODES[mode]:
            api = torch_npu.profiler
            profiler = api.profile(
                activities=[getattr(api.ProfilerActivity, name) for name in MODES[mode]],
                record_shapes=False, schedule=api.schedule(wait=0, warmup=0, active=1, repeat=1),
                on_trace_ready=lambda prof: prof.export_chrome_trace(str(trace)),
            )

        def checkpoint(event):
            fields = {}
            if event in ("warmup.enter", "profiler.active", "after.enter"):
                fields["stream"] = torch.npu.current_stream().stream_id
                fields["libraries"] = sorted({
                    Path(line.split()[-1]).name + "#" + line.split()[4]
                    for line in Path("/proc/self/maps").read_text().splitlines()
                    if any(lib in line for lib in ("libshmem", "libascendcl", "libprofiler"))
                })
            log(event, **fields)

        def exchange(label, shift):
            log(label + ".forward")
            # Rotate the payload so stale staging data cannot pass the next comparison.
            forward = workspace.qkv(*(qkv[shift:] + qkv[:shift]))
            log(label + ".reverse")
            reverse = tuple(workspace(t, reverse=True) for t in forward)
            return forward, reverse

        batches = run_probe(workspace, profiler, torch.npu.synchronize, checkpoint, exchange)
        dist.destroy_process_group()
        log("checking.exchange")
        check_exchange(torch, batches, local, expected)
        log("exchange.verified", batches=len(batches))
        counts = {}
        if profiler is not None:
            log("checking.trace")
            counts = trace_counts(trace, MODES[mode])
        log("complete", timed_events=counts)
    except Exception as error:
        log("error", kind=type(error).__name__)
        raise


def launch(mode, output):
    # Fresh workers per mode. A stalled collective must not consume the whole job.
    with tempfile.TemporaryDirectory() as cwd:
        command = [
            sys.executable, "-m", "torch.distributed.run", "--standalone",
            f"--nproc-per-node={RANKS}", "--max-restarts=0",
            str(Path(__file__).resolve()), mode, str(output),
        ]
        with subprocess.Popen(command, cwd=cwd, start_new_session=True) as proc:
            try:
                return proc.wait(timeout=240)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                return 124


def main():
    output = Path("buildkite-artifacts/shmem-diag").resolve()
    output.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        for rank in range(RANKS):
            (output / f"{mode}-rank{rank}.jsonl").write_text("")
    packages = {}
    for name in ("torch", "torch-npu", "vllm", "vllm-ascend", "cann-shmem", "mindiesd"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = "unknown"
    revision = subprocess.check_output(
        ["git", "-C", OMNI, "rev-parse", "HEAD"], text=True,
    ).strip()
    print(f"Omni {revision} {packages}", flush=True)
    results = {}
    for mode in MODES:
        print(f"[shmem] starting {mode}", flush=True)
        code = launch(mode, output)
        last = {}
        evidence = {}
        for rank in range(RANKS):
            path = output / f"{mode}-rank{rank}.jsonl"
            lines = path.read_text().splitlines() if path.exists() else []
            last[rank] = "missing"
            evidence[rank] = {}
            for line in lines:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                last[rank] = record.pop("event")
                if last[rank] == "error":
                    evidence[rank]["error"] = record["kind"]
                else:
                    evidence[rank]["phase"] = last[rank]
                for key in ("batches", "timed_events"):
                    if key in record:
                        evidence[rank][key] = record[key]
        results[mode] = {"exit": code, "last": last, "ranks": evidence}
        print(f"[shmem] {mode} {results[mode]}", flush=True)
        (output / "summary.json").write_text(json.dumps({
            "omni": revision, "packages": packages, "modes": results,
        }, indent=2))
        if mode == "off" and (code or set(last.values()) != {"complete"}):
            break
    return int(any(r["exit"] or set(r["last"].values()) != {"complete"} for r in results.values()))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.exit(main())
    worker(sys.argv[1], Path(sys.argv[2]))
