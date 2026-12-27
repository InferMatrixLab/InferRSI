"""Temporary four-rank probe of the Omni SHMEM barrier, without model weights."""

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


def run_barriers(workspace, profiler, sync, log):
    def fence(phase):
        log(phase + ".check")
        workspace._check_stream()
        log(phase + ".enter")
        workspace._fence()
        log(phase + ".submitted")
        sync()
        log(phase + ".done")

    fence("warmup")
    if profiler is not None:
        log("profiler.start")
        profiler.start()
        log("profiler.active")
    for i in range(2):
        fence(f"probe{i}")
    if profiler is not None:
        log("profiler.stop")
        profiler.stop()
        log("profiler.stopped")
    fence("after")
    log("closing")
    workspace.close()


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
        workspace = module.NPUUlyssesSymmetricMemory(1024 * 1024)
        profiler = None
        if MODES[mode]:
            api = torch_npu.profiler
            profiler = api.profile(
                activities=[getattr(api.ProfilerActivity, name) for name in MODES[mode]],
                record_shapes=False, on_trace_ready=None,
            )

        def checkpoint(event):
            fields = {}
            if event in ("warmup.check", "profiler.active", "after.check"):
                fields["stream"] = torch.npu.current_stream().stream_id
                fields["libraries"] = sorted({
                    Path(line.split()[-1]).name + "#" + line.split()[4]
                    for line in Path("/proc/self/maps").read_text().splitlines()
                    if any(lib in line for lib in ("libshmem", "libascendcl", "libprofiler"))
                })
            log(event, **fields)

        run_barriers(workspace, profiler, torch.npu.synchronize, checkpoint)
        dist.destroy_process_group()
        log("complete")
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
        for rank in range(RANKS):
            path = output / f"{mode}-rank{rank}.jsonl"
            lines = path.read_text().splitlines() if path.exists() else []
            last[rank] = "missing"
            for line in reversed(lines):
                try:
                    last[rank] = json.loads(line)["event"]
                    break
                except json.JSONDecodeError:
                    continue
        results[mode] = {"exit": code, "last": last}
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
