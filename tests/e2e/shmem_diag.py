"""Temporary full Hunyuan diagnostic. No optimization, scoring or publication."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

from agent_measurement import run_measurement, save_redacted_log

OMNI = Path("/workspace/vllm-omni")
TASK = Path(__file__).with_name("task") / "hunyuan-image-3-agent.json"
MODES = ("off", "http", "sync", "worker")
RANKS = 4
TIMEOUT = 1200


def prepare(snapshot, mode, output, requests):
    # The frozen files are private to this run. Never edit the image checkout.
    shutil.copyfile(Path(__file__).with_name("shmem_worker.py"), snapshot / "shmem_worker.py")
    (snapshot / "probe.json").write_text(json.dumps({
        "mode": mode, "marker": str(snapshot / "measuring"),
        "output": str(output), "requests": requests,
    }))
    diffusion = snapshot / "vllm_omni/diffusion"
    for name, hook in (
        ("worker/diffusion_worker.py", "install(DiffusionWorker)"),
        ("distributed/ulysses_symmetric_memory_npu.py",
         "instrument_fence(NPUUlyssesSymmetricMemory)"),
    ):
        source = diffusion / name
        if not source.is_file():
            raise RuntimeError(f"Missing Omni diagnostic target {name}")
        with source.open("a", encoding="utf-8") as handle:
            print("\nimport shmem_worker\nshmem_worker." + hook, file=handle)


def short_case(case, requests):
    params, = case["benchmark_params"]
    params.update(num_prompts=[requests], num_warmups=0)
    params.pop("baseline", None)


def run(mode, root, output):
    from inferrsi.benchmark.omni_http import omni_profile, upstream_omni

    task = json.loads(TASK.read_bytes())
    profile = {**task["profiling"], "record_shapes": True}
    frozen = root / "frozen"
    cases = frozen / "cases.json"
    case, = json.loads(cases.read_bytes())
    directory = root / case["test_name"]
    traces = directory / "traces"
    prepare(frozen, mode, output, profile["requests"])
    if mode in ("off", "worker"):
        short_case(case, profile["requests"])
        os.environ["PYTEST_PLUGINS"] = "shmem_worker"
        if mode == "worker":
            args = case["server_params"].setdefault("extra_cli_args", [])
            args.extend(upstream_omni._profiler_args(profile, traces))
            os.environ["ASCEND_WORK_PATH"] = str(traces)
        cases.write_text(json.dumps([case]))
    deadline = time.monotonic() + TIMEOUT - 30
    reports = upstream_omni.run_upstream(
        frozen, root, frozen, deadline=deadline,
        profile=profile if mode in ("http", "sync") else None,
    )
    report, = reports.values()
    facts = {"completed": report["completed"]}
    (root / "result.json").write_text(json.dumps(facts))
    if mode != "off":
        _, counts = omni_profile.read_kernels(directory, profile, deadline)
        facts["kernels"] = sum(counts.values())
        (root / "result.json").write_text(json.dumps(facts))


def launch(mode, root, output):
    command = [sys.executable, str(Path(__file__).resolve()), mode, str(root), str(output)]
    with (root / "runner.log").open("wb") as log:
        try:
            return run_measurement(
                command, timeout=TIMEOUT, stdout=log, stderr=subprocess.STDOUT,
            ).returncode
        except subprocess.TimeoutExpired:
            return 124


def summarize(mode, root, output, code, requests):
    evidence = root / "result.json"
    facts = json.loads(evidence.read_bytes()) if evidence.is_file() else {}
    ranks = {}
    for rank in range(RANKS):
        path = output / f"{mode}-rank{rank}.jsonl"
        events = []
        for line in path.read_text().splitlines():
            try:
                entry = json.loads(line)
                event = entry["event"]
                if event == "fence":
                    event = entry["phase"] + ".fence"
                events.append(event)
            except json.JSONDecodeError:
                continue
        required = ["warmup.done", "request0.fence", "request0.done",
                    f"request{requests - 1}.done"]
        if mode != "off":
            required.extend(["start.done", "stop.done"])
        if mode == "sync":
            required.extend(["start.pre_sync", "stop.pre_sync"])
        ranks[rank] = {"last": events[-1] if events else "missing",
                       "missing": [key for key in required if key not in events]}
    signals = set()
    for name in ("pytest.log", "server.log"):
        for path in root.glob(f"*/{name}"):
            with path.open(errors="replace") as stream:
                for line in stream:
                    for token in ("Segfault", "aclshmemi_call_barrier_on_stream_kernel",
                                  "EngineDeadError", "OutOfMemoryError", "KernelTimingError"):
                        if token in line:
                            signals.add(token)
    ok = (code == 0 and facts.get("completed") == requests
          and (mode == "off" or facts.get("kernels", 0) > 0)
          and not any(item["missing"] for item in ranks.values()) and not signals)
    return dict(exit=code, ok=ok, ranks=ranks, signals=sorted(signals), **facts)


def main():
    from huggingface_hub import snapshot_download

    from inferrsi.benchmark.omni_http.upstream_omni import freeze_runner

    output = Path("buildkite-artifacts/shmem-diag").resolve()
    if not output.is_dir():
        raise RuntimeError("Missing agent-prepared SHMEM artifact directory")
    task = json.loads(TASK.read_bytes())
    bench = task["omni_bench"]
    model = task["model"]
    weights = Path(snapshot_download(model["repo_id"], revision=model.get("revision"),
                                     local_files_only=True)).resolve(strict=True)
    os.environ.update(INFERRSI_E2E_MODEL_SNAPSHOT=str(weights), HF_HUB_OFFLINE="1")
    revision = subprocess.check_output(
        ["git", "-C", OMNI, "rev-parse", "HEAD"], text=True,
    ).strip()
    versions = {}
    for name in ("torch", "torch-npu", "vllm", "vllm-ascend", "cann-shmem", "mindiesd"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "unknown"
    print(f"Omni {revision} {versions}", flush=True)
    results = {}
    for mode in MODES:
        for name in ("runner.log", "pytest.log", "server.log"):
            (output / f"{mode}-{name}").unlink(missing_ok=True)
        for rank in range(RANKS):
            (output / f"{mode}-rank{rank}.jsonl").write_text("")
    with tempfile.TemporaryDirectory() as tmp:
        frozen = Path(tmp) / "protocol"
        freeze_runner(OMNI, frozen, bench["upstream_cases"], model["repo_id"],
                      concurrency=bench["concurrency"], expected_params=bench["expected_params"])
        for mode in MODES:
            print(f"[shmem] starting {mode}", flush=True)
            with tempfile.TemporaryDirectory() as work:
                root = Path(work)
                shutil.copytree(frozen, root / "frozen")
                code = launch(mode, root, output)
                result = summarize(mode, root, output, code, task["profiling"]["requests"])
                if not result["ok"]:
                    case = root / bench["upstream_cases"][0]
                    for log in (root / "runner.log", case / "pytest.log", case / "server.log"):
                        save_redacted_log(log, output / f"{mode}-{log.name}")
            print(f"[shmem] {mode} {result}", flush=True)
            results[mode] = result
            (output / "summary.json").write_text(json.dumps({
                "omni": revision, "packages": versions, "modes": results,
            }, indent=2))
            if mode == "off" and not result["ok"]:
                break
    return int(not all(result["ok"] for result in results.values()))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.exit(main())
    run(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
