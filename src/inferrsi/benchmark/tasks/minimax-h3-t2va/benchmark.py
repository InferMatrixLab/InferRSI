# SPDX-License-Identifier: Apache-2.0
"""Measure a MiniMax-H3 reference, or pass --candidate and --reference to test a patch."""

import datetime
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path

from optimization import (
    SCENARIOS,
    SERVE_FLAG_KEYS,
    SPEC,
    TASK_BYTES,
    InfrastructureError,
    PatchError,
    audio_digest,
    check_inputs,
    check_reference_video,
    checkout_engine,
    collect_tree_hashes,
    effective_serve_args,
    evaluate,
    fixed_serve_env,
    parser,
    probe_mp4,
    quality_decision,
    quality_metrics,
    read_measurement,
    read_patch,
    require_media_tools,
    serve_overrides,
    sha_file,
    static_patch_result,
    timing_gate,
    validate_devices,
    verified_patch,
    verify_reference,
    verify_snapshot,
    verify_task,
    workload_sha256,
)


class ServiceStartError(RuntimeError):
    """The launched server exited or did not become healthy."""


def log(message):
    print(f"[{time.strftime('%T')}] {message}", flush=True)


def fail(message):
    print(f"FATAL: {message}", file=sys.stderr, flush=True)
    raise SystemExit(1)


def _write_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, allow_nan=False), encoding="utf-8")


def _cuda_uuids(tokens):
    if all(token.startswith("GPU-") for token in tokens):
        return list(tokens)
    if not all(token.isdigit() for token in tokens):
        raise InfrastructureError("CUDA_VISIBLE_DEVICES mixes device indices and UUIDs")
    if not shutil.which("nvidia-smi"):
        raise InfrastructureError("nvidia-smi is required to resolve CUDA device indices")
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise InfrastructureError("nvidia-smi could not identify the assigned CUDA devices")
    table = {}
    for line in proc.stdout.splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) == 2 and cells[0].isdigit():
            table[cells[0]] = cells[1]
    try:
        return [table[token] for token in tokens]
    except KeyError as error:
        raise InfrastructureError(f"Unknown CUDA device index {error.args[0]}") from None


def _ascend_devices():
    # A scheduler can renumber a physical lease (e.g. cards 4..7) to logical 0..3.
    import ctypes as ct

    try:
        acl = ct.CDLL("libascendcl.so")
        count = ct.c_uint32()
        if acl.aclrtGetDeviceCount(ct.byref(count)) or count.value != SPEC["devices"]:
            raise InfrastructureError("ACL device count does not match the four-card lease")
        devices = []
        for logical in range(count.value):
            physical = ct.c_int(-1)
            rc = acl.aclrtGetPhyDevIdByLogicDevId(logical, ct.byref(physical))
            if rc or physical.value < 0:
                raise InfrastructureError(f"ACL cannot map logical device {logical}")
            devices.append(f"npu:{physical.value}")
        return devices
    except (OSError, AttributeError) as error:
        raise InfrastructureError("Ascend device mapping requires the ACL runtime") from error


def device_uuids():
    """Stable identities of the four explicitly assigned devices, in assigned order."""
    ascend = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    cuda = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if ascend and cuda:
        raise InfrastructureError(
            "ASCEND_RT_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES are both set; choose one backend")
    if not (ascend or cuda):
        raise InfrastructureError("ASCEND_RT_VISIBLE_DEVICES or CUDA_VISIBLE_DEVICES must be set")
    tokens = [token.strip() for token in (ascend or cuda).split(",")]
    try:
        if ascend:
            validate_devices([f"npu:{token}" for token in tokens])
            devices = _ascend_devices()
        else:
            devices = _cuda_uuids(tokens)
        validate_devices(devices)
        return devices
    except ValueError as error:
        raise InfrastructureError(str(error)) from None


def host_name():
    alias = os.environ.get("H3_HOST_ID", "").strip()
    if alias:
        return alias
    raw = os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", "")
    if not raw:
        raise InfrastructureError("cannot identify the host; set H3_HOST_ID")
    return "host-sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def runtime_id():
    fixed = os.environ.get("H3_RUNTIME_ID", "").strip()
    if fixed:
        return fixed
    packages = {f"{d.name}=={d.version}" for d in metadata.distributions() if d.name and d.version}
    version = ".".join(map(str, sys.version_info[:3]))
    material = [sys.implementation.name, version, *sorted(packages)]
    return "native:" + hashlib.sha256("\n".join(material).encode()).hexdigest()[:32]


def model_revision(root):
    for name, expected in SPEC["model_sha256"].items():
        try:
            if sha_file(Path(root) / name) != expected:
                raise InfrastructureError(f"model asset digest mismatch: {name}")
        except OSError as error:
            raise InfrastructureError(f"cannot read model asset {name}: {error}") from None
    return SPEC["model_revision"]


def reference_identity(root):
    devices = device_uuids()
    backend = validate_devices(devices)
    identity = {"devices": devices, "host": host_name(), "runtime_id": runtime_id(),
                "workload_sha256": workload_sha256(backend), "model_revision": model_revision(root)}
    if env := fixed_serve_env(backend):
        identity["serve_env"] = env
    return identity


def serve_argv(python, engine, root, port, overrides=None, *, backend):
    if overrides is None:
        overrides = serve_overrides(engine)
    args = effective_serve_args(backend, overrides)
    argv = [python, "-m", "vllm_omni.entrypoints.cli.main", "serve", str(Path(root) / "FL2VA"),
            "--omni", "--host", "127.0.0.1", "--port", str(port),
            "--trust-remote-code", "--task-type", "fl2va",
            "--stage-init-timeout", "1800", "--init-timeout", "1800"]
    for key, value in args.items():
        if key not in SERVE_FLAG_KEYS:
            argv.extend([f"--{key}", value])
        elif value.lower() in ("1", "true", "yes"):
            argv.append(f"--{key}")
        elif value.lower() not in ("0", "false", "no"):
            raise InfrastructureError(f"Invalid flag value for {key}: {value}")
    log(f"launching {backend} server with {args}")
    return argv, args


def server_environment(engine, log_path, backend, ipc_root):
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(engine) + (os.pathsep + existing if existing else "")
    home = Path(log_path).parent / "home"
    home.mkdir(parents=True, exist_ok=True)
    env["HOME"] = str(home)
    env["XDG_CACHE_HOME"] = str(home / ".cache")
    env.setdefault("FLASHINFER_WORKSPACE_DIR", str(home / "flashinfer"))
    for key in ("TMPDIR", "TMP", "TEMP", "VLLM_RPC_BASE_PATH"):
        env[key] = str(ipc_root)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(fixed_serve_env(backend))
    if backend == "ascend":
        env.setdefault("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        env.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
        env.setdefault("VLLM_OMNI_VIDEO_SYNC_TIMEOUT", "1200")
    return env


def verify_engine_import(python, engine, env):
    """Confirm the cloned engine precedes installed packages before any server starts."""
    script = ("import importlib.util;"
              "s=importlib.util.find_spec('vllm_omni');"
              "print(s.origin if s and s.origin else '')")
    try:
        proc = subprocess.run([python, "-B", "-c", script], cwd=str(engine), env=env,
                              capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise InfrastructureError(f"cannot probe the candidate import: {error}") from None
    if proc.returncode != 0 or not proc.stdout.strip():
        raise InfrastructureError("vllm_omni is not importable with the candidate checkout")
    origin = Path(proc.stdout.strip()).resolve()
    if not origin.is_relative_to(Path(engine).resolve()):
        raise InfrastructureError("vllm_omni does not resolve from the candidate checkout")


def require_free_port(port):
    if not 1 <= port <= 65535:
        raise InfrastructureError("invalid server port")
    try:
        with socket.socket() as holder:
            # Match the server: reuse closed connections in TIME_WAIT, never a live listener.
            holder.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            holder.bind(("127.0.0.1", port))
            holder.listen(1)
    except OSError as error:
        raise InfrastructureError(f"port {port} is not assignable: {error}") from None


def _short_ipc_root():
    base = Path("/tmp") if Path("/tmp").is_dir() else Path(tempfile.gettempdir())
    return Path(tempfile.mkdtemp(prefix="h3-", dir=str(base)))


def _group_exists(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_group(pgid, proc, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if proc.poll() is not None and not _group_exists(pgid):
            return True
        time.sleep(0.2)
    return proc.poll() is not None and not _group_exists(pgid)


def stop_server(proc):
    # The service starts a new session: its children can outlive the leader.
    for sig, timeout in ((signal.SIGTERM, 60), (signal.SIGKILL, 10)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass
        if _wait_group(proc.pid, proc, timeout):
            if hasattr(proc, "_h3_ipc_root"):
                shutil.rmtree(proc._h3_ipc_root, ignore_errors=True)
            return
    raise InfrastructureError("server process group did not exit")


def start_server(python, engine, root, port, log_path, timeout_s=1800, *, backend, overrides):
    require_free_port(port)
    ipc_root = _short_ipc_root()
    try:
        env = server_environment(engine, log_path, backend, ipc_root)
        verify_engine_import(python, engine, env)
        argv, effective = serve_argv(python, engine, root, port, overrides, backend=backend)
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as handle:
            proc = subprocess.Popen(argv, stdout=handle, stderr=subprocess.STDOUT,
                                    env=env, cwd=engine, start_new_session=True)
    except BaseException:
        shutil.rmtree(ipc_root, ignore_errors=True)
        raise
    proc._h3_ipc_root = ipc_root
    log(f"server pid {proc.pid}, log {log_path}")
    try:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise ServiceStartError(
                    f"server exited early with {proc.returncode}; see {log_path}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                    if resp.status == 200:
                        waited = timeout_s - (deadline - time.monotonic())
                        log(f"healthy on port {port} in {waited:.0f}s")
                        return proc, effective
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(3)
        raise ServiceStartError(f"health timeout after {timeout_s}s; see {log_path}")
    except BaseException:
        stop_server(proc)
        raise


def run_request(port, out_path, spec, timeout=3600):
    request = SPEC["request"]
    extra_params = {"task": request["task"],
                    "audio_flow_shift": request["audio_flow_shift"]}
    if spec.get("duration") is not None:
        extra_params["duration"] = spec["duration"]
    cmd = [
        "curl", "-q", "--noproxy", "*", "-sS", "--max-time", str(timeout),
        "-w", "\n__HTTP_CODE__:%{http_code}\n",
        "-X", "POST", f"http://127.0.0.1:{port}/v1/videos/sync",
        "--form-string", f"prompt={request['prompt']}",
        "-F", f"width={request['width']}", "-F", f"height={request['height']}",
        "-F", f"aspect_ratio={request['aspect_ratio']}",
        "-F", f"num_inference_steps={spec['steps']}",
        "-F", f"flow_shift={request['flow_shift']}",
        "-F", f"seed={request['seed']}",
        "-F", f"extra_params={json.dumps(extra_params)}",
        "-o", str(out_path),
    ]
    for key in ("num_frames", "fps", "quality"):
        if spec.get(key) is not None:
            cmd.extend(["-F", f"{key}={spec[key]}"])
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        raise InfrastructureError("curl is not installed") from None
    elapsed = time.perf_counter() - t0
    if proc.returncode:
        raise InfrastructureError(
            f"HTTP request failed with curl exit {proc.returncode}: {proc.stderr.strip()[:300]}")
    status = re.search(r"^__HTTP_CODE__:(\d{3})$", proc.stdout, re.MULTILINE)
    if not status:
        raise InfrastructureError("HTTP response did not report a status code")
    http_code = int(status[1])
    record = {"e2e_s": round(elapsed, 4), "rc": proc.returncode, "http_code": http_code,
              "stderr": proc.stderr.strip()[:500]}
    record["mp4_sha256"] = sha_file(out_path)
    if http_code == 200:
        record["mp4"] = probe_mp4(out_path)
    else:
        record["mp4"] = {"exists": Path(out_path).exists(), "valid_decode": False}
        if Path(out_path).exists() and Path(out_path).stat().st_size < 16384:
            record["error_body"] = Path(out_path).read_text(errors="replace")[:500]
    return record


def run_scenario(name, port, out_dir):
    spec = SCENARIOS[name]
    document = {"scenario": name, "warmups": [], "runs": []}
    for group in ("warmups", "runs"):
        for index in range(1, SPEC["measurement"][group] + 1):
            label = f"{group[:-1]}{index}"
            log(f"measure {name} {label} start (steps={spec['steps']})")
            record = run_request(port, out_dir / f"measure_{name}_{label}.mp4", spec)
            document[group].append(record)
            log(f"measure {name} {label} done e2e={record['e2e_s']}s http={record['http_code']}")
            if not record["mp4"]["valid_decode"]:
                document["failure"] = "candidate_failure"
                return document
    samples = [record["e2e_s"] for record in document["runs"]]
    document["summary"] = {"e2e_list_s": samples, "mean_e2e_s": round(statistics.mean(samples), 4),
                           "median_e2e_s": statistics.median(samples)}
    return document


def quality_check(output, port, tier, reference, reference_dir):
    thresholds = SPEC["quality"]["tiers"][tier]
    results = {}
    for name in SCENARIOS:
        rel = reference["reference_videos"][name]
        source = reference_dir / rel
        check_reference_video(source, reference, name)
        layout = reference["layouts"][name]
        records, paths, metrics = [], [], {}
        for index in (1, 2):
            path = output / "mp4" / f"quality{index}_{name}_run1.mp4"
            record = run_request(port, path, SCENARIOS[name])
            records.append(record)
            paths.append(path)
            _write_json(output / "raw" / f"{name}_quality{index}.json",
                        {"scenario": name, "runs": [record]})
            if not record["mp4"]["valid_decode"] or record["mp4"]["layout"] != layout:
                break
        else:
            metrics = quality_metrics(source, *paths)
        result = quality_decision(thresholds, name, reference, records, metrics)
        results[name] = {"reference_video": rel, **result}
    return {"dataset": SPEC["quality"]["dataset"], "tier": tier, "thresholds": thresholds,
            "scenarios": results, "passed": all(r["passed"] for r in results.values())}


def write_snapshot(output, candidate):
    snapshot = output / "snapshot"
    snapshot.mkdir()
    shutil.copyfile(candidate, snapshot / "candidate.py")
    for name, data in TASK_BYTES.items():
        (snapshot / name).write_bytes(data)
    identity = collect_tree_hashes(snapshot)
    _write_json(output / "identity.json", identity)
    return identity


def write_reference(output, identity, serve_args, describe):
    videos, audio, e2e = {}, {}, {}
    (output / "reference").mkdir()
    for name in SCENARIOS:
        rel = f"reference/{name}_run1.mp4"
        shutil.copyfile(output / "mp4" / f"measure_{name}_run1.mp4", output / rel)
        media = probe_mp4(output / rel)
        audio[name] = audio_digest(media)
        if not audio[name]:
            fail(f"retained baseline video for {name} has no complete decoded audio")
        sample, layout = read_measurement(output, name, audio[name])
        if sample is None or layout != media["layout"]:
            fail(f"unstable baseline audio or media layout for {name}")
        e2e[name], videos[name] = sample["median_s"], rel
    now = datetime.datetime.now(datetime.timezone.utc)
    document = {**identity, "schema_version": 1, "e2e": e2e,
                "measured_at": now.isoformat(timespec="seconds"),
                "build": {"commit": SPEC["revision"], "describe": describe},
                "serve_args": serve_args, "reference_videos": videos, "audio_sha256": audio}
    _write_json(output / "reference.json", document)
    print(json.dumps(document, indent=2, allow_nan=False), flush=True)
    return 0


@contextmanager
def serving(args, engine, backend, overrides, *, quality=False):
    phase = "quality" if quality else "measure"
    port = args.port + int(quality)
    proc, options = start_server(args.python, engine, args.model, port,
                                 args.output_dir / "logs" / f"{phase}_server.log",
                                 timeout_s=args.health_timeout, backend=backend,
                                 overrides=overrides)
    try:
        yield port, options
    finally:
        stop_server(proc)


def diagnostic(args, engine, backend, overrides, reference, settings):
    # Replay the real requests in a separate process. Do not create scorable raw files.
    output = args.output_dir
    with serving(args, engine, backend, overrides) as (port, _):
        for name, spec in SCENARIOS.items():
            clip = output / "mp4" / f"diagnostic_{name}.mp4"
            row = run_request(port, clip, spec)
            media = row["mp4"]
            if (row["http_code"] != 200 or not media["valid_decode"]
                    or media.get("layout") != reference["layouts"][name]
                    or audio_digest(media) != reference["audio_sha256"][name]):
                raise InfrastructureError(f"Unusable diagnostic response for {name}")
    candidate_sha, _ = verified_patch(output, args.candidate, expected=settings["snapshot"])
    reference_files = settings["reference_files"]
    verify_reference(args.reference, reference_files)
    _write_json(output / "diagnostic.json", {
        "candidate_sha256": candidate_sha, "scenarios": list(SCENARIOS),
        "reference_sha256": reference_files["reference.json"],
    })
    return 0


def run(args):
    output = args.output_dir = args.output_dir.resolve()
    candidate = args.candidate
    # Freeze before validation: model verification can take minutes on a large checkpoint.
    reference_files = collect_tree_hashes(args.reference) if candidate else None
    reference = check_inputs(args)
    if output.exists() and (candidate or not output.is_dir() or any(output.iterdir())):
        fail(f"output must be new (or empty for a reference): {output}")
    require_media_tools()
    repo = args.repo.resolve(strict=True)
    args.model = args.model.resolve(strict=True)
    commit = SPEC["revision"]
    identity = reference_identity(args.model)
    verify_task()
    backend = validate_devices(identity["devices"])
    if candidate:
        changed = [key for key, value in identity.items() if value != reference.get(key)]
        if changed:
            fail(f"reference provenance mismatch: {', '.join(changed)}")
        verify_reference(args.reference, reference_files)
        settings = {"reference": str(args.reference.resolve()), "tier": args.tier,
                    "target_speedup": args.target_speedup,
                    "reference_files": reference_files}
    output.mkdir(parents=True, exist_ok=not candidate)
    with tempfile.TemporaryDirectory(prefix="h3-engine-") as temporary:
        engine = Path(temporary) / "engine"
        try:
            patch = b""
            if candidate:
                settings["snapshot"] = write_snapshot(output, candidate)
                patch = read_patch(output / "snapshot/candidate.py")
                (output / "engine.patch").write_bytes(patch)
            checkout_engine(repo, commit, patch, engine)
            overrides = serve_overrides(engine)
        except PatchError as error:
            if not candidate or args.diagnostic_only:
                raise
            result = static_patch_result(output / "snapshot/candidate.py", error.reason)
            verify_snapshot(output, candidate, expected=settings["snapshot"])
            verify_reference(args.reference, reference_files)
            _write_json(output / "result.json", result)
            print(error, file=sys.stderr)
            return 2
        (output / "mp4").mkdir()
        if args.diagnostic_only:
            return diagnostic(args, engine, backend, overrides, reference, settings)
        with serving(args, engine, backend, overrides) as (port, options):
            for name in SCENARIOS:
                data = run_scenario(name, port, output / "mp4")
                _write_json(output / "raw" / f"{name}_measure.json", data)
                if not candidate and data.get("failure"):
                    fail(f"baseline measurement failed for scenario {name}")
        if not candidate:
            desc = subprocess.run(["git", "-C", repo, "describe", "--always", commit],
                                  capture_output=True, text=True)
            return write_reference(output, identity, options, desc.stdout.strip() or commit[:12])
        if not timing_gate(output, reference).get("reason"):
            with serving(args, engine, backend, overrides, quality=True) as (port, _):
                quality = quality_check(output, port, args.tier, reference, args.reference)
            _write_json(output / "quality.json", quality)
        result = evaluate(output, candidate, settings)
        _write_json(output / "result.json", result)
        print(json.dumps(result, allow_nan=False), flush=True)
        return 0 if result["status"] == "completed" else 2


def main():
    cli = parser(require_reference=False)
    cli.description = __doc__
    cli.add_argument("--candidate", type=Path, help="Encoded cumulative patch with --reference")
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--python", default=sys.executable)
    cli.add_argument("--diagnostic-only", action="store_true",
                     help="Profile one request per scenario without producing a score")
    args = cli.parse_args()
    if args.diagnostic_only and not args.candidate:
        cli.error("--diagnostic-only requires --candidate and --reference")
    if bool(args.candidate) != bool(args.reference):
        cli.error("Supply both --candidate and --reference, or omit both to measure a reference")
    try:
        return run(args)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        fail(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
