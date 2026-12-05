"""Shared helpers for the MiniMax-H3 nightly protocol: server lifecycle and client runs.

Everything specific to one workload instance lives in ``workload.json``. This module only
knows the contract: a request shape per scenario, launch flags, and one client invocation.
"""

import hashlib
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
WORKLOAD = PROTOCOL / "workload.json"

_WORKLOAD = json.loads(WORKLOAD.read_text(encoding="utf-8"))
REQUEST = _WORKLOAD["request"]
SCENARIOS = {item["id"]: item for item in _WORKLOAD["scenarios"]}
DEFAULT_SERVE = dict(_WORKLOAD["serve_defaults"])

# A candidate may override these launch flags through <candidate>/.h3-serve.json.
WHITELIST = set(_WORKLOAD.get("serve_overridable") or DEFAULT_SERVE)
FLAG_KEYS = {"enforce-eager", "vae-use-tiling"}


def log(message):
    print(f"[{time.strftime('%T')}] {message}", flush=True)


def scenario_ids():
    return list(SCENARIOS)


def scenario(name):
    if name not in SCENARIOS:
        raise SystemExit(f"unknown scenario '{name}'; workload.json declares {scenario_ids()}")
    return SCENARIOS[name]


def workload_sha256():
    """Fingerprint the measured contract; a reference is only valid for the same workload."""
    measured = {key: _WORKLOAD[key]
                for key in ("request", "scenarios", "serve_defaults") if key in _WORKLOAD}
    canonical = json.dumps(measured, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def device_uuids():
    """Stable identities of the cards this run may use; an index can be remapped.

    An unset CUDA_VISIBLE_DEVICES means the run may use every card on the host, so the
    reference records all of them. Produce the reference and measure under the same
    lease, or the comparison is refused.
    """
    lease = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    argv = ["nvidia-smi"] + (["-i", lease] if lease else [])
    argv += ["--query-gpu=uuid", "--format=csv,noheader"]
    proc = subprocess.run(argv, capture_output=True, text=True)
    if proc.returncode != 0:
        fail(f"nvidia-smi could not identify the devices: {proc.stderr.strip()}")
    uuids = sorted({line.strip() for line in proc.stdout.splitlines() if line.strip()})
    if not uuids:
        fail("nvidia-smi reported no device UUIDs")
    return uuids


WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth"}


def _edges_digest(path, chunk=64 * 1024):
    """Hash the first and last chunk: a cheap content sample for a multi-gigabyte file."""
    digest = hashlib.sha256()
    size = path.stat().st_size
    with open(path, "rb") as handle:
        digest.update(handle.read(chunk))
        if size > chunk:
            handle.seek(max(chunk, size - chunk))
            digest.update(handle.read(chunk))
    return digest.digest()


def _snapshot_links(path):
    """Digest of an HF snapshot's entries: each is a symlink named by its content hash."""
    entries = sorted(p for p in path.rglob("*") if p.is_symlink() or p.is_file())
    if not entries:
        return None
    digest = hashlib.sha256()
    for entry in entries:
        if not entry.is_symlink():
            return None
        digest.update(entry.relative_to(path).as_posix().encode("utf-8") + b"\0")
        digest.update(os.readlink(entry).encode("utf-8") + b"\0")
    return digest.hexdigest()


def _weights_manifest(path):
    """Digest of weight names, sizes and sampled bytes; no full-content read."""
    weights = sorted(p for p in path.rglob("*")
                     if p.is_file() and p.suffix in WEIGHT_SUFFIXES)
    if not weights:
        fail(f"no weight files ({', '.join(sorted(WEIGHT_SUFFIXES))}) under {path}; "
             "cannot bind the reference")
    digest = hashlib.sha256()
    for weight in weights:
        digest.update(weight.relative_to(path).as_posix().encode("utf-8") + b"\0")
        digest.update(str(weight.stat().st_size).encode("ascii") + b"\0")
        digest.update(_edges_digest(weight))
    return digest.hexdigest()


def model_revision(root):
    """Identify the weights, not the directory name.

    An HF cache snapshot is identified by its commit directory and by its symlink targets,
    which are the blob content hashes, so a same-name directory with different links is
    rejected without hashing gigabytes. Inside the snapshot, every link path is stored as
    written, so the symlink and its target are both part of the digest. Any other layout,
    including a dereferenced snapshot, is identified by a manifest of weight names, sizes
    and sampled first and last chunks. Bytes outside the sampled ranges are not covered, so
    re-run the setup when weights change in place.
    """
    path = Path(root).resolve()
    if path.parent.name == "snapshots":
        links = _snapshot_links(path)
        if links is not None:
            return "hf-snapshot:" + path.name + ":" + links
    return "weights-manifest:" + _weights_manifest(path)


def host_name():
    return os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME")


def model_root(explicit=None):
    root = explicit or os.environ.get("H3_MODEL_ROOT")
    if not root:
        raise SystemExit("H3_MODEL_ROOT or --model-root is required; refusing to guess a path")
    path = Path(root)
    if not path.is_dir():
        raise SystemExit(f"model root does not exist: {path}")
    return path


def serve_argv(python, project, root, port):
    """Compose the serve command; candidate overrides are validated, never merged loosely."""
    args = dict(DEFAULT_SERVE)
    override = Path(project) / ".h3-serve.json"
    if override.is_file():
        requested = json.loads(override.read_text(encoding="utf-8"))
        for key, value in requested.items():
            if key not in WHITELIST:
                raise SystemExit(f"serve override '{key}' is not in the frozen whitelist")
            args[key] = str(value)
        log(f"serve overrides applied from {override}")
    # The fl2va partition serves both the t2va and fl2va request tasks; the request's own
    # task comes from workload.json and is passed by the client.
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
    # Caches must live somewhere this process can write. A shared account often has an
    # unreadable $HOME/.cache, which breaks flashinfer and diffusers at import time.
    home = Path(env.get("H3_SERVER_HOME") or Path(log_path).parent / "home")
    home.mkdir(parents=True, exist_ok=True)
    env["HOME"] = str(home)
    env["XDG_CACHE_HOME"] = str(home / ".cache")
    env.setdefault("FLASHINFER_WORKSPACE_DIR", str(home / "flashinfer"))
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


def _client_argv(python, name, port, out_dir, tag, *, warmups, runs):
    spec = scenario(name)
    argv = [python, str(CLIENT), "--framework", "omni", "--port", str(port),
            "--out-dir", str(out_dir), "--tag", f"{tag}_{name}",
            "--steps", str(spec["steps"]), "--duration", str(spec["duration"]),
            "--task", REQUEST["task"],
            "--prompt", REQUEST["prompt"], "--seed", str(REQUEST["seed"]),
            "--width", str(REQUEST["width"]), "--height", str(REQUEST["height"]),
            "--aspect-ratio", REQUEST["aspect_ratio"],
            "--flow-shift", str(REQUEST["flow_shift"]),
            "--audio-flow-shift", str(REQUEST["audio_flow_shift"]),
            "--warmups", str(warmups), "--runs", str(runs), "--timeout", "3600",
            "--result-json", str(Path(out_dir) / f"{tag}_{name}.json")]
    if spec.get("num_frames") is not None:
        argv.extend(["--num-frames", str(spec["num_frames"]), "--fps", str(spec["fps"])])
    if spec.get("quality") is not None:
        argv.extend(["--quality", spec["quality"]])
    return argv


def _invoke(argv, result_json):
    proc = subprocess.run(argv, capture_output=True, text=True)
    record = {"argv": argv, "returncode": proc.returncode,
              "stdout_tail": proc.stdout[-2000:], "stderr_tail": proc.stderr[-2000:]}
    if proc.returncode != 0:
        record["failure"] = ("candidate_failure" if proc.returncode in (2, 3)
                             else "client_failed")
        return record, None
    return record, json.loads(Path(result_json).read_text(encoding="utf-8"))


def run_scenario(python, name, port, out_dir, tag):
    """Invoke the frozen client once per scenario; 1 warmup + 3 timed runs."""
    out_dir = Path(out_dir)
    result_json = out_dir / f"{tag}_{name}.json"
    record, document = _invoke(_client_argv(python, name, port, out_dir, tag,
                                            warmups=1, runs=3), result_json)
    if document is None:
        return record
    summary = document.get("summary") or {}
    record.update(median_s=summary.get("median_e2e_s"), mean_s=summary.get("mean_e2e_s"),
                  samples_s=summary.get("e2e_list_s"), result_json=str(result_json),
                  mp4_run1=str(out_dir / f"{tag}_{name}_run1.mp4"))
    if record["median_s"] is None:
        record["failure"] = "candidate_failure"
    return record


def run_scenario_once(python, name, port, out_dir, tag):
    """One request without warmup, used by the quality check."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result_json = out_dir / f"{tag}_{name}.json"
    record, document = _invoke(_client_argv(python, name, port, out_dir, tag,
                                            warmups=0, runs=1), result_json)
    if document is None:
        return record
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
