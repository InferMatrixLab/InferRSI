# SPDX-License-Identifier: Apache-2.0
"""Measure a MiniMax-H3 T2VA vLLM-Omni candidate against a frozen reference.

With --candidate and --reference the entry applies one cumulative Git patch (encoded as a
single Python string literal in candidate.py) to a clean checkout of the pinned baseline
revision, times every scenario in task.json through POST /v1/videos/sync, runs the
determinism and retained-video quality gate, and writes result.json.

Without --candidate and --reference it measures the clean baseline checkout in --repo and
writes a frozen reference directory (reference.json and the retained reference videos) to
--output-dir. No device libraries are imported at module load or for --help.
"""

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def _load_optimization():
    """Load the sibling protocol module without shadowing other packages' ``optimization``."""
    path = Path(__file__).resolve().with_name("optimization.py")
    name = "minimax_h3_t2va_optimization"
    existing = sys.modules.get(name)
    if existing is not None and Path(getattr(existing, "__file__", "")).resolve() == path:
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


optimization = _load_optimization()
SPEC = optimization.SPEC
TASK_DIR = optimization.TASK_DIR
TASK_FILES = optimization.TASK_FILES
PatchError = optimization.PatchError
ServeOverrideError = optimization.ServeOverrideError
checkout_engine = optimization.checkout_engine
collect_tree_hashes = optimization.collect_tree_hashes
evaluate = optimization.evaluate
invalid_patch_result = optimization.invalid_patch_result
parser = optimization.parser
read_patch = optimization.read_patch
reference_static = optimization.reference_static
scenario = optimization.scenario
scenario_ids = optimization.scenario_ids
serve_overrides = optimization.serve_overrides
sha_file = optimization.sha_file
static_patch_result = optimization.static_patch_result
workload_sha256 = optimization.workload_sha256

FLAG_KEYS = {"enforce-eager", "vae-use-tiling"}
PSNR_RE = re.compile(r"average:([0-9.]+|inf)")
SSIM_RE = re.compile(r"All:([0-9.]+)")
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def log(message):
    print(f"[{time.strftime('%T')}] {message}", flush=True)


def fail(message):
    print(f"FATAL: {message}", file=sys.stderr, flush=True)
    raise SystemExit(1)


def _device_sort_key(item):
    return (0, int(item)) if item.isdigit() else (1, item)


def _ascend_visible():
    return (os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
            or os.environ.get("ASCEND_VISIBLE_DEVICES", "").strip())


def device_uuids():
    """Stable identities of the devices this run may use, for CUDA or Ascend.

    CUDA runs report nvidia-smi UUIDs for the CUDA_VISIBLE_DEVICES lease (every card on
    the host when unset). Ascend runs report npu:<id> for the ASCEND_RT_VISIBLE_DEVICES /
    ASCEND_VISIBLE_DEVICES lease, or the device table of npu-smi info when no lease is
    set. Produce the reference and measure under the same device lease.
    """
    ascend = _ascend_visible()
    if ascend:
        ids = sorted({part.strip() for part in ascend.split(",") if part.strip()},
                     key=_device_sort_key)
        if not ids:
            fail("ASCEND_RT_VISIBLE_DEVICES names no device")
        return [f"npu:{item}" for item in ids]
    lease = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if shutil.which("nvidia-smi"):
        argv = ["nvidia-smi"] + (["-i", lease] if lease else [])
        argv += ["--query-gpu=uuid", "--format=csv,noheader"]
        proc = subprocess.run(argv, capture_output=True, text=True)
        if proc.returncode != 0:
            fail(f"nvidia-smi could not identify the devices: {proc.stderr.strip()}")
        uuids = sorted({line.strip() for line in proc.stdout.splitlines() if line.strip()})
        if not uuids:
            fail("nvidia-smi reported no device UUIDs")
        return uuids
    if shutil.which("npu-smi"):
        proc = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=60)
        if proc.returncode == 0:
            ids = set()
            for line in proc.stdout.splitlines():
                stripped = line.strip()
                if not (stripped.startswith("|") and stripped.endswith("|")):
                    continue
                cells = [cell.strip() for cell in stripped[1:-1].split("|")]
                if not cells:
                    continue
                tokens = cells[0].split()
                if len(tokens) == 1 and tokens[0].isdigit():
                    ids.add(tokens[0])
            if ids:
                return [f"npu:{item}" for item in sorted(ids, key=_device_sort_key)]
    fail("cannot identify devices: set CUDA_VISIBLE_DEVICES or ASCEND_RT_VISIBLE_DEVICES, "
         "or provide nvidia-smi / npu-smi")


def host_name():
    return os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME")


def model_revision(root):
    """Identify the weights by their bytes, not by a path or a link name."""
    path = Path(root).resolve()
    entries = sorted(p for p in path.rglob("*") if p.is_file() or p.is_symlink())
    if not entries:
        fail(f"no files under {path}; cannot bind the reference")
    digest = hashlib.sha256()
    for entry in entries:
        try:
            target = entry.resolve(strict=True)
        except (OSError, RuntimeError):
            fail(f"model entry {entry} does not resolve; cannot bind the reference")
        if not target.is_file():
            fail(f"model entry {entry} does not resolve to a file")
        digest.update(entry.relative_to(path).as_posix().encode("utf-8") + b"\0")
        digest.update(str(target.stat().st_size).encode("ascii") + b"\0")
        file_digest = hashlib.sha256()
        with target.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                file_digest.update(chunk)
        digest.update(file_digest.digest())
    prefix = ("hf-snapshot:" + path.name + ":"
              if path.parent.name == "snapshots" else "model-tree:")
    return prefix + digest.hexdigest()


def reference_identity(root):
    return {"host": host_name(), "workload_sha256": workload_sha256(),
            "model_revision": model_revision(root), "devices": device_uuids()}


def verify_reference(document, root):
    """Refuse a reference produced for another host, device set, workload or model."""
    keys = ("host", "workload_sha256", "model_revision", "devices")
    recorded = {key: document.get(key) for key in keys}
    missing = [key for key, value in recorded.items() if not value]
    if missing:
        fail(f"reference.json lacks provenance fields {missing}; measure the reference again")
    current = reference_identity(root)
    mismatched = [key for key, value in recorded.items() if value != current[key]]
    if mismatched:
        details = "; ".join(f"{key}: reference={recorded[key]!r} current={current[key]!r}"
                            for key in mismatched)
        fail(f"reference provenance mismatch ({details}); measure the reference again")


def serve_argv(python, engine, root, port, overrides=None):
    """Compose the serve command; candidate overrides are validated, never merged loosely."""
    args = dict(SPEC["serve_defaults"])
    requested = overrides if overrides is not None else serve_overrides(engine)
    for key, value in requested.items():
        args[key] = str(value)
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


def start_server(python, engine, root, port, log_path, timeout_s=1800, overrides=None):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(engine)
    home = Path(log_path).parent / "home"
    home.mkdir(parents=True, exist_ok=True)
    env["HOME"] = str(home)
    env["XDG_CACHE_HOME"] = str(home / ".cache")
    env.setdefault("FLASHINFER_WORKSPACE_DIR", str(home / "flashinfer"))
    argv, effective = serve_argv(python, engine, root, port, overrides)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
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


def probe_mp4(path):
    info = {"exists": Path(path).exists(), "size_bytes": 0, "valid_decode": False,
            "streams": [], "error": None}
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        info["error"] = "missing_or_empty"
        return info
    info["size_bytes"] = path.stat().st_size
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries",
             "stream=index,codec_type,codec_name,width,height,r_frame_rate,nb_frames,"
             "duration,sample_rate,channels",
             "-of", "json", str(path)],
            stderr=subprocess.STDOUT, text=True, timeout=60)
        data = json.loads(out)
        info["streams"] = data.get("streams", [])
        types = {stream.get("codec_type") for stream in info["streams"]}
        info["has_video"] = "video" in types
        info["has_audio"] = "audio" in types
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-map", "0:a:0",
             "-f", "null", "-"],
            capture_output=True, text=True, timeout=120)
        info["valid_decode"] = proc.returncode == 0
        if proc.returncode != 0:
            info["error"] = proc.stderr.strip()[:500]
    except Exception as error:  # noqa: BLE001 - probe failure is recorded in the evidence
        info["error"] = str(error)[:500]
    return info


def run_request(port, out_path, spec, timeout=3600):
    request = SPEC["request"]
    extra_params = {"task": request["task"],
                    "audio_flow_shift": request["audio_flow_shift"]}
    if spec.get("duration") is not None:
        extra_params["duration"] = spec["duration"]
    cmd = [
        "curl", "-sS", "-w", "\n__HTTP_CODE__:%{http_code}\n", "--max-time", str(timeout),
        "-X", "POST", f"http://127.0.0.1:{port}/v1/videos/sync",
        "-F", f"prompt={request['prompt']}",
        "-F", f"width={request['width']}", "-F", f"height={request['height']}",
        "-F", f"aspect_ratio={request['aspect_ratio']}",
        "-F", f"num_inference_steps={spec['steps']}",
        "-F", f"flow_shift={request['flow_shift']}",
        "-F", f"seed={request['seed']}",
        "-F", f"extra_params={json.dumps(extra_params)}",
        "-o", str(out_path),
    ]
    if spec.get("num_frames") is not None:
        cmd.extend(["-F", f"num_frames={spec['num_frames']}"])
    if spec.get("fps") is not None:
        cmd.extend(["-F", f"fps={spec['fps']}"])
    if spec.get("quality") is not None:
        cmd.extend(["-F", f"quality={spec['quality']}"])
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    http_code = None
    for line in proc.stdout.splitlines():
        if line.startswith("__HTTP_CODE__:"):
            try:
                http_code = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
    record = {"e2e_s": round(elapsed, 4), "rc": proc.returncode, "http_code": http_code,
              "stderr": proc.stderr.strip()[:500]}
    if proc.returncode == 0 and http_code == 200:
        record["mp4"] = probe_mp4(out_path)
    else:
        record["mp4"] = {"exists": Path(out_path).exists(), "valid_decode": False}
        if Path(out_path).exists() and Path(out_path).stat().st_size < 16384:
            record["error_body"] = Path(out_path).read_text(errors="replace")[:500]
    return record


def run_scenario(name, port, out_dir, tag, timeout=3600):
    """Invoke one scenario with the frozen warmup and timed run counts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = scenario(name)
    document = {"scenario": name, "warmups": [], "runs": []}

    def fire(label):
        output = out_dir / f"{tag}_{name}_{label}.mp4"
        log(f"{tag} {name} {label} start (steps={spec['steps']})")
        record = run_request(port, output, spec, timeout=timeout)
        ok = bool(record.get("mp4", {}).get("valid_decode"))
        log(f"{tag} {name} {label} done e2e={record.get('e2e_s')}s "
            f"http={record.get('http_code')} valid_mp4={ok}")
        return record, ok

    for index in range(SPEC["measurement"]["warmups"]):
        record, ok = fire(f"warmup{index + 1}")
        document["warmups"].append(record)
        if not ok:
            document["failure"] = "candidate_failure"
            return document
    for index in range(SPEC["measurement"]["runs"]):
        record, ok = fire(f"run{index + 1}")
        document["runs"].append(record)
        if not ok:
            document["failure"] = "candidate_failure"
            return document
    samples = [record["e2e_s"] for record in document["runs"]]
    document["summary"] = {"e2e_list_s": samples,
                           "mean_e2e_s": round(statistics.mean(samples), 4),
                           "median_e2e_s": round(statistics.median(samples), 4)}
    return document


def run_scenario_once(name, port, out_dir, tag, timeout=3600):
    """One request without warmup, used by the quality check."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f"{tag}_{name}_run1.mp4"
    record = run_request(port, output, scenario(name), timeout=timeout)
    return record


def ffmpeg_metric(reference, candidate, filter_name, pattern):
    proc = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", str(reference), "-i", str(candidate),
         "-lavfi", f"[0:v][1:v]{filter_name}", "-f", "null", "-"],
        capture_output=True, text=True, timeout=600)
    match = pattern.search(proc.stderr)
    if not match:
        raise RuntimeError(f"{filter_name} produced no score: {proc.stderr[-500:]}")
    value = match.group(1)
    return float("inf") if value == "inf" else float(value)


def quality_check(output, engine, model, port, tier, reference_doc, reference_dir,
                  health_timeout, python):
    """Run every scenario twice and gate determinism plus fidelity against the reference."""
    thresholds = SPEC["quality"]["tiers"][tier]
    document = {"dataset": SPEC["quality"]["dataset"], "tier": tier,
                "thresholds": thresholds, "scenarios": {}}
    server = None
    try:
        server, _ = start_server(
            python, engine, model, port, output / "logs" / "quality_server.log",
            timeout_s=health_timeout)
        for name in scenario_ids():
            runs = []
            failed = False
            for index in (1, 2):
                tag = f"quality{index}"
                record = run_scenario_once(name, port, output / "mp4", tag)
                raw_path = output / "raw" / f"{name}_quality{index}.json"
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                raw_path.write_text(
                    json.dumps({"scenario": name, "runs": [record]}, indent=2), encoding="utf-8")
                if not record.get("mp4", {}).get("valid_decode"):
                    failed = True
                    break
                runs.append(output / "mp4" / f"{tag}_{name}_run1.mp4")
            if failed:
                document["scenarios"][name] = {
                    "failure": "candidate_failure", "passed": False, "reasons": ["invalid_output"],
                    "determinism_psnr_db": None, "psnr_db": None, "ssim": None}
                continue
            reference_video = Path(reference_dir) / reference_doc["reference_videos"][name]
            determinism = ffmpeg_metric(runs[0], runs[1], "psnr", PSNR_RE)
            psnr = ffmpeg_metric(reference_video, runs[0], "psnr", PSNR_RE)
            ssim = ffmpeg_metric(reference_video, runs[0], "ssim", SSIM_RE)
            reasons = []
            if thresholds["require_deterministic"] and determinism != float("inf"):
                reasons.append("nondeterministic")
            if psnr < thresholds["psnr_db"]:
                reasons.append("psnr_below_threshold")
            if ssim < thresholds["ssim"]:
                reasons.append("ssim_below_threshold")
            document["scenarios"][name] = {
                "reference_video": reference_doc["reference_videos"][name],
                "determinism_psnr_db": "inf" if determinism == float("inf") else determinism,
                "psnr_db": psnr, "ssim": ssim, "passed": not reasons, "reasons": reasons}
        document["passed"] = all(entry["passed"] for entry in document["scenarios"].values())
        return document
    finally:
        stop_server(server)


def write_snapshot(output, candidate):
    snapshot = output / "snapshot"
    snapshot.mkdir()
    shutil.copyfile(candidate, snapshot / "candidate.py")
    for name in TASK_FILES:
        shutil.copyfile(TASK_DIR / name, snapshot / name)
    identity = {path.name: sha_file(path) for path in sorted(snapshot.iterdir())}
    (output / "identity.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")


def write_result(output, document):
    (output / "result.json").write_text(json.dumps(document, indent=2), encoding="utf-8")


def run_candidate(args):
    output = args.output_dir.resolve()
    repo = args.repo.resolve(strict=True)
    model = args.model.resolve(strict=True)
    reference = args.reference.resolve(strict=True)
    if not 1 <= args.port <= 65534:
        fail("--port must be in 1..65534")
    if args.health_timeout <= 0:
        fail("--health-timeout must be positive")
    try:
        reference_doc = reference_static(reference)
    except ValueError as error:
        fail(str(error))
    verify_reference(reference_doc, model)
    try:
        output.mkdir(parents=True)
    except FileExistsError:
        fail(f"output directory already exists: {output}")
    candidate = args.candidate.resolve(strict=True)
    write_snapshot(output, candidate)
    try:
        patch = read_patch(candidate)
    except ValueError as error:
        write_result(output, invalid_patch_result(candidate))
        print(error, file=sys.stderr)
        raise SystemExit(2) from None
    (output / "engine.patch").write_bytes(patch)
    settings = {"repo": str(repo), "model": str(model), "reference": str(reference),
                "tier": args.tier, "port": args.port,
                "health_timeout": args.health_timeout,
                "reference_files": collect_tree_hashes(reference)}
    commit = reference_doc["build"]["commit"]
    with tempfile.TemporaryDirectory(prefix="minimax-h3-engine-") as temporary:
        engine = Path(temporary) / "engine"
        try:
            checkout_engine(repo, commit, patch, engine)
        except PatchError as error:
            write_result(output, static_patch_result(candidate, error.reason))
            print(f"candidate patch rejected: {error.reason}", file=sys.stderr)
            raise SystemExit(2) from None
        try:
            overrides = serve_overrides(engine)
        except ServeOverrideError as error:
            write_result(output, static_patch_result(candidate, "invalid_serve_override"))
            print(str(error), file=sys.stderr)
            raise SystemExit(2) from None
        server = None
        try:
            server, _ = start_server(
                args.python, engine, model, args.port,
                output / "logs" / "measure_server.log",
                timeout_s=args.health_timeout, overrides=overrides)
            (output / "raw").mkdir()
            for name in scenario_ids():
                document = run_scenario(name, args.port, output / "mp4", "measure")
                (output / "raw" / f"{name}_measure.json").write_text(
                    json.dumps(document, indent=2), encoding="utf-8")
        finally:
            stop_server(server)
        needs_quality = True
        cap = SPEC["measurement"]["cap"]
        for name in scenario_ids():
            document = json.loads(
                (output / "raw" / f"{name}_measure.json").read_text(encoding="utf-8"))
            if (document.get("failure")
                    or len(document["runs"]) != SPEC["measurement"]["runs"]):
                needs_quality = False
                break
            median_s = statistics.median(record["e2e_s"] for record in document["runs"])
            if median_s / reference_doc["e2e"][name] > cap:
                needs_quality = False
                break
        if needs_quality:
            quality = quality_check(output, engine, model, args.port + 1, args.tier,
                                    reference_doc, reference, args.health_timeout,
                                    args.python)
            (output / "quality.json").write_text(json.dumps(quality, indent=2),
                                                 encoding="utf-8")
        result = evaluate(output, candidate, settings)
        write_result(output, result)
        print(json.dumps(result), flush=True)
        return 0 if result["status"] == "completed" else 2


def _git_output(repo, *args):
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    return proc.returncode, proc.stdout.strip()


def run_reference(args):
    repo = args.repo.resolve(strict=True)
    model = args.model.resolve(strict=True)
    output = args.output_dir.resolve()
    code, commit = _git_output(repo, "rev-parse", "HEAD")
    if code != 0 or not _GIT_SHA_RE.fullmatch(commit):
        fail("--repo must be a git checkout with a valid HEAD commit to freeze a reference")
    code, status = _git_output(repo, "status", "--short")
    if code != 0:
        fail("--repo is not a readable git checkout")
    if status:
        fail("--repo must be a clean checkout to freeze a baseline reference")
    code, describe = _git_output(repo, "describe", "--always", "--dirty")
    if code != 0 or not describe:
        describe = commit[:12]
    if output.exists():
        if not output.is_dir() or any(output.iterdir()):
            fail(f"output directory is not empty: {output}")
    else:
        output.mkdir(parents=True)
    try:
        overrides = serve_overrides(repo)
    except ServeOverrideError as error:
        fail(str(error))
    server = None
    try:
        server, serve_args = start_server(
            args.python, repo, model, args.port, output / "logs" / "measure_server.log",
            timeout_s=args.health_timeout, overrides=overrides)
        (output / "raw").mkdir(exist_ok=True)
        for name in scenario_ids():
            document = run_scenario(name, args.port, output / "mp4", "measure")
            (output / "raw" / f"{name}_measure.json").write_text(
                json.dumps(document, indent=2), encoding="utf-8")
            if (document.get("failure")
                    or len(document["runs"]) != SPEC["measurement"]["runs"]):
                fail(f"baseline measurement failed for scenario {name}")
    finally:
        stop_server(server)
    e2e = {}
    videos = {}
    (output / "reference").mkdir(exist_ok=True)
    for name in scenario_ids():
        document = json.loads(
            (output / "raw" / f"{name}_measure.json").read_text(encoding="utf-8"))
        e2e[name] = statistics.median(record["e2e_s"] for record in document["runs"])
        source = output / "mp4" / f"measure_{name}_run1.mp4"
        if not source.is_file():
            fail(f"missing retained baseline video for scenario {name}")
        rel = f"reference/{name}_run1.mp4"
        shutil.copyfile(source, output / rel)
        videos[name] = rel
    document = {
        "schema_version": 1,
        "e2e": e2e,
        "measured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "host": host_name(),
        "workload_sha256": workload_sha256(),
        "model_revision": model_revision(model),
        "devices": device_uuids(),
        "build": {"commit": commit, "describe": describe},
        "serve_args": serve_args,
        "reference_videos": videos,
        "note": ("Produced by benchmark.py on the target machine; pass this directory as "
                 "--reference to measure candidates."),
    }
    (output / "reference.json").write_text(json.dumps(document, indent=2), encoding="utf-8")
    print(json.dumps(document, indent=2), flush=True)
    return 0


def main():
    cli = parser(require_reference=False)
    cli.description = __doc__
    cli.add_argument("--candidate", type=Path,
                     help="Encoded cumulative patch with --reference")
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--python", default=sys.executable)
    args = cli.parse_args()
    if bool(args.candidate) != bool(args.reference):
        cli.error("Supply both --candidate and --reference, or omit both to measure a reference")
    if args.candidate:
        return run_candidate(args)
    return run_reference(args)


if __name__ == "__main__":
    raise SystemExit(main())
