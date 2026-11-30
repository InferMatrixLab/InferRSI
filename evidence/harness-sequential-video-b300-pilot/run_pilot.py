"""Compare two GPU video evaluation schedules with matched end-to-end requests."""

import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener

from inferrsi.harness.evaluator import project_steps

MODEL_ALIAS = "fastwan2-b300-pilot"
FORM = {
    "model": MODEL_ALIAS,
    "prompt": "A small red sailboat crosses a calm lake, a wide shot in soft morning light.",
    "size": "832x480",
    "num_frames": 49,
    "fps": 16,
    "num_inference_steps": 3,
    "guidance_scale": 1.0,
}
SEEDS = (1357, 2458, 3569)
VARIANTS = {
    "A": [],
    "B": ["--vae-patch-parallel-size", "2", "--vae-use-tiling"],
    "C": ["--video-output-transport", '{"enable_device_postprocess":true}'],
}
HTTP = build_opener(ProxyHandler({}))


def abba_attempts(reference, candidate, *, prefix):
    """Follow the ordinary step order and keep adjacent candidate groups on one instance."""
    fixed = {"quality_command": [], "measure_command": [], "warmups": 0, "repetitions": 2}
    sides = [step["side"] for step in project_steps(fixed) if step["phase"] == "measurement"]
    if sides != ["baseline", "candidate", "candidate", "baseline"]:
        raise ValueError(f"Expected an A-B-B-A control, got {sides}")
    return [
        (f"{prefix}-{reference.lower()}-first", reference, [(reference + "1", SEEDS[:1])]),
        (f"{prefix}-{candidate.lower()}", candidate,
         [(candidate + "1", SEEDS[:2]), (candidate + "2", SEEDS[2:])]),
        (f"{prefix}-{reference.lower()}-last", reference, [(reference + "2", SEEDS[1:])]),
    ]


def schedule():
    return [
        ("sequential-a", "A", [("A", SEEDS)]),
        ("sequential-b", "B", [("B", SEEDS)]),
        ("sequential-c", "C", [("C", SEEDS)]),
        *abba_attempts("A", "B", prefix="abba"),
    ]


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_http(base, path, *, data=None, timeout=5):
    request = Request(base + path, data=data)
    with HTTP.open(request, timeout=timeout) as response:
        return response.read(), dict(response.headers.items())


def gpu_status(ids):
    output = subprocess.check_output(
        [
            "nvidia-smi", "-i", ids,
            "--query-gpu=uuid,name,memory.used,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = [
        [value.strip() for value in line.split(",")]
        for line in output.strip().splitlines()
    ]
    return [
        {"uuid": uid, "name": name, "memory_mib": int(memory),
         "utilization": int(util), "temperature_c": int(temperature)}
        for uid, name, memory, util, temperature in rows
    ]


def wait_ready(process, base, deadline):
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Video server exited before readiness ({process.returncode})")
        try:
            read_http(base, "/health", timeout=2)
            body, _ = read_http(base, "/v1/models", timeout=2)
            if MODEL_ALIAS in {row["id"] for row in json.loads(body)["data"]}:
                return
        except (URLError, TimeoutError):
            pass
        time.sleep(0.25)
    raise TimeoutError("Video server did not become ready")


class DeviceContentionError(RuntimeError):
    """A different service occupied a GPU during this attempt."""


def gpu_compute_groups(ids):
    output = subprocess.check_output(
        [
            "nvidia-smi", "-i", ids, "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    groups = {}
    for line in output.splitlines():
        pid = int(line)
        try:
            groups[pid] = os.getpgid(pid)
        except ProcessLookupError:
            continue
    return groups


def stop_server(process):
    for signum, timeout in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            process.wait()
            return True
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            process.poll()
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                process.wait()
                return True
            time.sleep(0.2)
    return False


def request_video(base, path, seed):
    data = urlencode({**FORM, "seed": seed}).encode()
    start = time.perf_counter()
    video, headers = read_http(base, "/v1/videos/sync", data=data, timeout=300)
    elapsed = time.perf_counter() - start
    headers = {key.lower(): value for key, value in headers.items()}
    if headers.get("content-type", "").partition(";")[0] != "video/mp4":
        raise ValueError("The video endpoint did not return MP4")
    path.write_bytes(video)
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "json",
        "-show_entries", "stream=width,height,nb_frames,avg_frame_rate", str(path),
    ]))
    stream = probe["streams"][0]
    if (
        f'{stream["width"]}x{stream["height"]}' != FORM["size"]
        or int(stream["nb_frames"]) != FORM["num_frames"]
        or Fraction(stream["avg_frame_rate"]) != FORM["fps"]
    ):
        raise ValueError(f"Unexpected video stream: {stream}")
    return {
        "seed": seed, "client_seconds": elapsed,
        "server_seconds": headers.get("x-inference-time-s"), "bytes": len(video),
        "video": path.name, "stream": stream,
        "sha256": hashlib.sha256(video).hexdigest(),
    }


def run_attempt(
    args, name, variant, groups, expected_uuids, *, variant_flags=None, idle_wait_seconds=15,
):
    if variant_flags is None:
        variant_flags = VARIANTS[variant]
    wait_started = time.monotonic()
    waiting = False
    idle_since = None
    while True:
        before = gpu_status(args.gpus)
        if [row["uuid"] for row in before] != expected_uuids:
            raise RuntimeError("The selected device pair changed")
        if all(row["memory_mib"] < 256 and row["utilization"] == 0 for row in before):
            if idle_wait_seconds is not None or idle_since is not None:
                break
            idle_since = time.monotonic()
            time.sleep(2)
            continue
        idle_since = None
        if idle_wait_seconds is not None and time.monotonic() - wait_started >= idle_wait_seconds:
            raise RuntimeError(f"The selected device pair is busy before {name}: {before}")
        if not waiting:
            print(f"Waiting for the retained device pair before {name}", flush=True)
            waiting = True
        time.sleep(2 if idle_wait_seconds is None else 0.25)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    directory = args.output / name
    directory.mkdir()
    base = f"http://127.0.0.1:{port}"
    command = [
        sys.executable, "-B", "-m", "vllm_omni.entrypoints.cli.main", "serve",
        str(args.model), "--omni", "--host", "127.0.0.1", "--port", str(port),
        "--served-model-name", MODEL_ALIAS, "--dtype", "bfloat16", "--enforce-eager",
        "--ulysses-degree", "2", *variant_flags,
    ]
    environment = dict(os.environ)
    environment.update(
        PYTHONPATH=os.pathsep.join((str(args.omni), str(args.dependencies))),
        CUDA_VISIBLE_DEVICES=",".join(expected_uuids), HF_HUB_OFFLINE="1",
        HF_MODULES_CACHE=str(args.output / "hf-modules"),
        CUDA_CACHE_PATH=str(directory / "cuda-cache"),
        TRITON_CACHE_DIR=str(directory / "triton-cache"), OMP_NUM_THREADS="4",
    )
    record = {
        "variant": variant, "variant_flags": variant_flags, "before": before,
        "command": command, "samples": [], "started_at": time.time(),
    }
    write_json(directory / "started.json", record)
    start = time.perf_counter()
    with (directory / "server.log").open("wb") as output:
        process = subprocess.Popen(
            command, cwd=args.omni, env=environment, stdout=output,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
        owned_pids = set()
        try:
            wait_ready(process, base, time.monotonic() + 240)
            record["ready_seconds"] = time.perf_counter() - start
            record["ready_gpus"] = gpu_status(args.gpus)
            if any(row["memory_mib"] < 1024 for row in record["ready_gpus"]):
                raise RuntimeError("Readiness did not show allocations on both GPUs")
            compute_groups = gpu_compute_groups(args.gpus)
            owned_pids = {pid for pid, group in compute_groups.items() if group == process.pid}
            record["ready_compute_groups"] = compute_groups
            if not owned_pids:
                raise RuntimeError("No GPU client was verified in the service process group")
            if set(compute_groups) - owned_pids:
                raise DeviceContentionError("Another GPU process was present before warmup")
            record["warmup"] = request_video(base, directory / "warmup.mp4", 889)
            for group, seeds in groups:
                for seed in seeds:
                    sample = request_video(base, directory / f"{group}-{seed}.mp4", seed)
                    record["samples"].append({"group": group, **sample})
                    print(f"{name} {group} seed={seed} {sample['client_seconds']:.3f}s", flush=True)
            if any(group != process.pid for group in gpu_compute_groups(args.gpus).values()):
                raise DeviceContentionError("Another GPU process overlapped the measured service")
            record["status"] = "completed"
        except BaseException as error:
            record.update(status="failed", error=str(error))
            raise
        finally:
            cleanup_start = time.perf_counter()
            record["process_group_empty"] = stop_server(process)
            foreign_allocation = False
            for _ in range(40):
                after = gpu_status(args.gpus)
                idle = all(row["memory_mib"] < 256 for row in after)
                if idle:
                    break
                groups = gpu_compute_groups(args.gpus)
                foreign_allocation = bool(
                    owned_pids and groups and not owned_pids.intersection(groups)
                    and process.pid not in groups.values()
                )
                if record["process_group_empty"] and foreign_allocation:
                    break
                time.sleep(0.25)
            record["after"] = after
            record["gpu_idle_after_cleanup"] = idle
            record["foreign_allocation_after_cleanup"] = foreign_allocation
            record["cleanup_verified"] = record["process_group_empty"] and (
                idle or foreign_allocation
            )
            record["cleanup_seconds"] = time.perf_counter() - cleanup_start
            record["wall_seconds"] = time.perf_counter() - start
            record["ended_at"] = time.time()
            write_json(directory / "record.json", record)
    if not record["cleanup_verified"]:
        raise RuntimeError(f"Unverified cleanup after {name}")
    print(f"{name} complete, wall {record['wall_seconds']:.3f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("omni", "model", "dependencies", "output", "model-manifest"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--gpus", required=True, help="Two nvidia-smi device indices")
    parser.add_argument("--through", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for name in ("omni", "model", "dependencies", "output", "model_manifest"):
        setattr(args, name, getattr(args, name).resolve())
    jobs = schedule()
    if args.dry_run:
        print(json.dumps({"request": FORM, "variants": VARIANTS, "attempts": jobs}, indent=2))
        return
    devices = gpu_status(args.gpus)
    identities = [row["uuid"] for row in devices]
    if len(set(identities)) != 2 or any("B300" not in row["name"] for row in devices):
        raise ValueError("Expected exactly two distinct B300 GPUs")
    args.output.mkdir(parents=True, exist_ok=True)
    runtime = subprocess.check_output(
        ["git", "-C", str(args.omni), "rev-parse", "HEAD"], text=True,
    ).strip()
    plan = {
        "runtime": runtime, "device_ids": identities, "request": FORM, "seeds": SEEDS,
        "variants": VARIANTS, "schedule": jobs,
        "model_manifest_sha256": hashlib.sha256(args.model_manifest.read_bytes()).hexdigest(),
    }
    plan = json.loads(json.dumps(plan))
    path = args.output / "plan.json"
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError("Retained plan disagrees with the current command")
    else:
        write_json(path, plan)
    for name, variant, groups in jobs[:args.through]:
        prior = args.output / name / "record.json"
        if prior.exists():
            record = json.loads(prior.read_text())
            if record["status"] != "completed" or not record["cleanup_verified"]:
                raise RuntimeError(f"Inspect failed attempt {name} before continuing")
            continue
        run_attempt(args, name, variant, groups, identities)


if __name__ == "__main__":
    main()
