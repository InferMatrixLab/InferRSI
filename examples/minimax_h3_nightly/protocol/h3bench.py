"""Shared helpers for the MiniMax-H3 nightly protocol: server lifecycle and client runs."""

import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROTOCOL = Path(__file__).resolve().parent
CLIENT = PROTOCOL / "client_bench.py"

# Frozen request shapes. Both scenarios reuse one server process.
SCENARIOS = {
    "8step": {"steps": 8, "duration": 8.7, "num_frames": 209, "fps": 24, "quality": None},
    "50step": {"steps": 50, "duration": 5.0, "num_frames": None, "fps": None,
               "quality": "lossless"},
}

# Baseline launch arguments, measured on the reference build. A candidate may override a
# whitelisted subset through <candidate>/.h3-serve.json; every result records the effective set.
DEFAULT_SERVE = {
    "num-gpus": "4",
    "usp": "4",
    "ring": "1",
    "text-encoder-tp-size": "4",
    "vae-patch-parallel-size": "4",
    "vae-parallel-mode": "tile",
    "vae-use-tiling": "1",
}

WHITELIST = set(DEFAULT_SERVE) | {"tensor-parallel-size", "enforce-eager"}
FLAG_KEYS = {"enforce-eager", "vae-use-tiling"}


def log(message):
    print(f"[{time.strftime('%T')}] {message}", flush=True)


def model_root(explicit=None):
    root = explicit or os.environ.get("H3_MODEL_ROOT")
    if not root:
        raise SystemExit("H3_MODEL_ROOT or --model-root is required; refusing to guess a path")
    path = Path(root)
    if not path.is_dir():
        raise SystemExit(f"model root does not exist: {path}")
    return path


def serve_argv(python, project, root, port):
    """Compose the frozen serve command; candidate overrides are validated, never merged loosely."""
    args = dict(DEFAULT_SERVE)
    override = Path(project) / ".h3-serve.json"
    if override.is_file():
        requested = json.loads(override.read_text(encoding="utf-8"))
        for key, value in requested.items():
            if key not in WHITELIST:
                raise SystemExit(f"serve override '{key}' is not in the frozen whitelist")
            args[key] = str(value)
        log(f"serve overrides applied from {override}")
    argv = [python, "-m", "vllm_omni.entrypoints.cli.main", "serve", str(root),
            "--omni", "--host", "127.0.0.1", "--port", str(port),
            "--trust-remote-code", "--task-type", "fl2va",
            "--stage-init-timeout", "1800", "--init-timeout", "1800"]
    for key, value in args.items():
        if key in FLAG_KEYS:
            if str(value).lower() in ("1", "true", "yes"):
                argv.append(f"--{key}")
            continue
        argv.extend([f"--{key}", value])
    log("serve argv: " + " ".join(argv))
    return argv, args


def start_server(python, project, root, port, log_path, timeout_s=1800):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(project)
    env.setdefault("HOME", str(Path(log_path).parent))
    argv, effective = serve_argv(python, project, root, port)
    handle = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(argv, stdout=handle, stderr=subprocess.STDOUT,
                            env=env, preexec_fn=os.setsid)
    log(f"server pid {proc.pid}, log {log_path}")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stop_server(proc)
            raise SystemExit(f"server exited early with {proc.returncode}; see {log_path}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                if resp.status == 200:
                    waited = timeout_s - (deadline - time.monotonic())
                    log(f"healthy on port {port} in {waited:.0f}s")
                    return proc, effective
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(3)
    stop_server(proc)
    raise SystemExit(f"health timeout after {timeout_s}s; see {log_path}")


def stop_server(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(60):
        if proc.poll() is not None:
            return
        time.sleep(1)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_scenario(python, name, port, out_dir, tag):
    """Invoke the frozen client once per scenario; it performs 1 warmup + 3 timed runs."""
    spec = SCENARIOS[name]
    result_json = Path(out_dir) / f"{tag}_{name}.json"
    argv = [python, str(CLIENT), "--framework", "omni", "--port", str(port),
            "--out-dir", str(out_dir), "--tag", f"{tag}_{name}",
            "--steps", str(spec["steps"]), "--duration", str(spec["duration"]),
            "--warmups", "1", "--runs", "3", "--timeout", "3600",
            "--result-json", str(result_json)]
    if spec["num_frames"] is not None:
        argv.extend(["--num-frames", str(spec["num_frames"]), "--fps", str(spec["fps"])])
    if spec["quality"] is not None:
        argv.extend(["--quality", spec["quality"]])
    proc = subprocess.run(argv, capture_output=True, text=True)
    record = {"argv": argv, "returncode": proc.returncode,
              "stdout_tail": proc.stdout[-2000:], "stderr_tail": proc.stderr[-2000:]}
    if proc.returncode != 0:
        record["failure"] = ("candidate_failure" if proc.returncode in (2, 3)
                             else "client_failed")
        return record
    document = json.loads(result_json.read_text(encoding="utf-8"))
    summary = document.get("summary") or {}
    record.update(median_s=summary.get("median_e2e_s"), mean_s=summary.get("mean_e2e_s"),
                  samples_s=summary.get("e2e_list_s"), result_json=str(result_json),
                  mp4_run1=str(Path(out_dir) / f"{tag}_{name}_run1.mp4"))
    if record["median_s"] is None:
        record["failure"] = "candidate_failure"
    return record


def run_scenario_once(python, name, port, out_dir, tag):
    """One request without warmup, used by the quality check."""
    spec = SCENARIOS[name]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result_json = out_dir / f"{tag}_{name}.json"
    argv = [python, str(CLIENT), "--framework", "omni", "--port", str(port),
            "--out-dir", str(out_dir), "--tag", f"{tag}_{name}",
            "--steps", str(spec["steps"]), "--duration", str(spec["duration"]),
            "--warmups", "0", "--runs", "1", "--timeout", "3600",
            "--result-json", str(result_json)]
    if spec["num_frames"] is not None:
        argv.extend(["--num-frames", str(spec["num_frames"]), "--fps", str(spec["fps"])])
    if spec["quality"] is not None:
        argv.extend(["--quality", spec["quality"]])
    proc = subprocess.run(argv, capture_output=True, text=True)
    record = {"argv": argv, "returncode": proc.returncode,
              "stderr_tail": proc.stderr[-1000:]}
    if proc.returncode != 0:
        record["failure"] = ("candidate_failure" if proc.returncode in (2, 3)
                             else "client_failed")
        return record
    document = json.loads(result_json.read_text(encoding="utf-8"))
    samples = [run.get("e2e_s") for run in document.get("runs", [])]
    record.update(samples_s=samples, mp4_run1=str(out_dir / f"{tag}_{name}_run1.mp4"))
    return record


def write_result(path, document):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(document, indent=2), encoding="utf-8")
    log(f"result written to {path}")


def fail(message):
    print(f"FATAL: {message}", file=sys.stderr, flush=True)
    raise SystemExit(1)
