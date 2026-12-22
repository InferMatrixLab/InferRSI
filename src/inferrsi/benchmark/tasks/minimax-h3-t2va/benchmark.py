# SPDX-License-Identifier: Apache-2.0
"""Measure a MiniMax-H3 T2VA vLLM-Omni candidate against a frozen reference.

With --candidate and --reference the entry applies one cumulative Git patch (encoded as a
single Python string literal in candidate.py) to a clean checkout of the pinned baseline
revision, times every scenario in task.json through POST /v1/videos/sync, runs the
determinism and retained-video quality gate, and writes result.json.

Without --candidate and --reference it measures a clean checkout of the pinned baseline
revision in --repo and writes a frozen reference directory (reference.json and the
retained reference videos) to --output-dir. No device libraries are imported at module
load or for --help.
"""

import datetime
import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from fractions import Fraction
from importlib import metadata
from pathlib import Path

from optimization import (
    SERVE_FLAG_KEYS,
    SPEC,
    TASK_DIR,
    TASK_FILES,
    PatchError,
    ServeOverrideError,
    audio_digest,
    checkout_engine,
    collect_tree_hashes,
    effective_serve_args,
    evaluate,
    invalid_patch_result,
    parser,
    quality_reasons,
    read_patch,
    reference_layout,
    reference_static,
    scenario,
    scenario_ids,
    scenario_measurement,
    serve_overrides,
    sha_file,
    static_patch_result,
    validate_devices,
    workload_sha256,
)

PSNR_RE = re.compile(r"average:([0-9.]+|inf)")
SSIM_RE = re.compile(r"All:([0-9.]+)")


class InfrastructureError(RuntimeError):
    """The host, tools, devices or frozen reference cannot produce a score."""


class ServiceStartError(RuntimeError):
    """The launched server exited or did not become healthy."""


class MediaDecodeError(RuntimeError):
    """A retrieved MP4 could not be probed or fully decoded."""


def log(message):
    print(f"[{time.strftime('%T')}] {message}", flush=True)


def fail(message):
    print(f"FATAL: {message}", file=sys.stderr, flush=True)
    raise SystemExit(1)


def _write_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, allow_nan=False), encoding="utf-8")


def _validated_devices(devices):
    try:
        return validate_devices(devices)
    except ValueError as error:
        raise InfrastructureError(str(error)) from None


def _lease_tokens(raw, name):
    tokens = [part.strip() for part in raw.split(",")]
    if any(not token for token in tokens):
        raise InfrastructureError(f"{name} contains an empty device entry")
    return tokens


def _cuda_uuids(tokens):
    if all(token.startswith("GPU-") for token in tokens):
        return list(tokens)
    indices = [token for token in tokens if token.isdigit()]
    if len(indices) != len(tokens):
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
    uuids = []
    for token in tokens:
        if token not in table:
            raise InfrastructureError(f"CUDA device index {token} is not present on this host")
        uuids.append(table[token])
    return uuids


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
    if ascend:
        tokens = _lease_tokens(ascend, "ASCEND_RT_VISIBLE_DEVICES")
        if any(not token.isdigit() for token in tokens):
            raise InfrastructureError("ASCEND_RT_VISIBLE_DEVICES must name numeric NPU ids")
        _validated_devices([f"npu:{token}" for token in tokens])
        devices = _ascend_devices()
    elif cuda:
        tokens = _lease_tokens(cuda, "CUDA_VISIBLE_DEVICES")
        devices = _cuda_uuids(tokens)
    else:
        raise InfrastructureError(
            "ASCEND_RT_VISIBLE_DEVICES or CUDA_VISIBLE_DEVICES must name the assigned devices; "
            "refusing to use every visible device")
    _validated_devices(devices)
    return devices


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
    distributions = set()
    for distribution in metadata.distributions():
        name = distribution.metadata.get("Name") if distribution.metadata else None
        if name and distribution.version:
            distributions.add(f"{name}=={distribution.version}")
    material = [
        sys.implementation.name,
        ".".join(str(part) for part in sys.version_info[:3]),
        *sorted(distributions),
    ]
    digest = hashlib.sha256("\n".join(material).encode("utf-8")).hexdigest()
    return "native:" + digest[:32]


def verify_model(root):
    """Check every pinned model asset by bytes before any server starts."""
    root = Path(root).resolve(strict=True)
    assets = SPEC.get("model_sha256")
    if not isinstance(assets, dict) or not assets:
        raise InfrastructureError("task.json lacks pinned model_sha256 assets")
    for name in sorted(assets):
        expected = assets[name]
        try:
            target = root / name
            if not target.is_file():
                raise InfrastructureError(f"model asset is missing: {name}")
            digest = sha_file(target)
        except OSError as error:
            raise InfrastructureError(f"cannot read model asset {name}: {error}") from None
        if digest != expected:
            raise InfrastructureError(f"model asset digest mismatch: {name}")
    return root


def model_revision(root):
    verify_model(root)
    revision = SPEC.get("model_revision")
    if not isinstance(revision, str) or not revision:
        raise InfrastructureError("task.json lacks a pinned model revision")
    return revision


def reference_identity(root):
    return {"devices": device_uuids(), "host": host_name(), "runtime_id": runtime_id(),
            "workload_sha256": workload_sha256(), "model_revision": model_revision(root)}


def verify_reference(document, root):
    """Refuse a reference produced for another host, runtime, device set, workload or model."""
    keys = ("host", "runtime_id", "workload_sha256", "model_revision", "devices")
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


def _media_tool(tool):
    if shutil.which(tool) is None:
        raise InfrastructureError(f"{tool} is not installed")
    return tool


def _media_run(argv, timeout, description):
    try:
        return subprocess.run(argv, capture_output=True, timeout=timeout)
    except FileNotFoundError:
        raise InfrastructureError(f"{argv[0]} is not installed") from None
    except subprocess.TimeoutExpired:
        raise InfrastructureError(f"{description} timed out") from None


def require_media_tools():
    """Fail before model loading when ffmpeg/ffprobe or the metric filters are absent."""
    _media_tool("curl")
    _media_tool("ffmpeg")
    _media_tool("ffprobe")
    version = _media_run(["ffprobe", "-version"], 30, "ffprobe version")
    if version.returncode != 0:
        raise InfrastructureError("ffprobe could not report its version")
    filters = _media_run(["ffmpeg", "-hide_banner", "-filters"], 60, "ffmpeg filters")
    if filters.returncode != 0:
        raise InfrastructureError("ffmpeg could not list its filters")
    listing = filters.stdout.decode("utf-8", "replace")
    if not re.search(r"\bpsnr\b", listing) or not re.search(r"\bssim\b", listing):
        raise InfrastructureError("ffmpeg lacks the psnr or ssim filter required for quality")
    encoders = _media_run(["ffmpeg", "-hide_banner", "-encoders"], 60, "ffmpeg encoders")
    if encoders.returncode or b"pcm_f64le" not in encoders.stdout.split():
        raise InfrastructureError("ffmpeg lacks the pcm_f64le audio encoder")


def serve_model_path(root):
    """Serve the FL2VA partition when the model root keeps native partition folders."""
    root = Path(root)
    partition = root / "FL2VA"
    return str(partition if partition.is_dir() else root)


def serve_argv(python, engine, root, port, overrides=None, backend=None, devices=None):
    """Compose the serve command from the frozen backend defaults and validated overrides."""
    if backend is None:
        devices = devices if devices is not None else device_uuids()
        backend = _validated_devices(devices)
    if overrides is None:
        overrides = serve_overrides(engine)
    args = effective_serve_args(backend, overrides)
    argv = [python, "-m", "vllm_omni.entrypoints.cli.main", "serve", serve_model_path(root),
            "--omni", "--host", "127.0.0.1", "--port", str(port),
            "--trust-remote-code", "--task-type", "fl2va",
            "--stage-init-timeout", "1800", "--init-timeout", "1800"]
    for key, value in args.items():
        text = str(value)
        if key in SERVE_FLAG_KEYS:
            if text.lower() in ("1", "true", "yes"):
                argv.append(f"--{key}")
            elif text.lower() in ("0", "false", "no", ""):
                continue
            else:
                raise InfrastructureError(f"serve option {key} is not a flag value: {text!r}")
            continue
        argv.extend([f"--{key}", text])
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
    env["TMPDIR"] = str(ipc_root)
    env["TMP"] = str(ipc_root)
    env["TEMP"] = str(ipc_root)
    env["VLLM_RPC_BASE_PATH"] = str(ipc_root)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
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
    probe_env = dict(env)
    probe_env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        proc = subprocess.run([python, "-B", "-c", script], cwd=str(engine), env=probe_env,
                              capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise InfrastructureError(f"cannot probe the candidate import: {error}") from None
    if proc.returncode != 0 or not proc.stdout.strip():
        raise InfrastructureError("vllm_omni is not importable with the candidate checkout")
    origin = Path(proc.stdout.strip()).resolve()
    if not origin.is_relative_to(Path(engine).resolve()):
        raise InfrastructureError("vllm_omni does not resolve from the candidate checkout")


def require_free_port(port):
    if not 1 <= port <= 65534:
        raise InfrastructureError("--port must be in 1..65534")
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
    if proc is None:
        return
    pgid = getattr(proc, "_h3_pgid", None)
    ipc_root = getattr(proc, "_h3_ipc_root", None)
    if pgid is None and proc.poll() is None:
        try:
            pgid = os.getpgid(proc.pid)
        except ProcessLookupError:
            pgid = None
    if pgid is not None:
        if proc.poll() is None or _group_exists(pgid):
            if _group_exists(pgid):
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            if not _wait_group(pgid, proc, 60):
                if _group_exists(pgid):
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                if not _wait_group(pgid, proc, 10):
                    raise InfrastructureError("server process group did not exit")
        if proc.poll() is None:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                raise InfrastructureError("server process did not exit") from None
        if _group_exists(pgid):
            raise InfrastructureError("server process group is still alive")
    if ipc_root is not None:
        shutil.rmtree(ipc_root, ignore_errors=True)


def start_server(python, engine, root, port, log_path, timeout_s=1800, overrides=None, *,
                 backend=None, devices=None):
    devices = devices if devices is not None else device_uuids()
    if backend is None:
        backend = _validated_devices(devices)
    require_free_port(port)
    ipc_root = _short_ipc_root()
    try:
        env = server_environment(engine, log_path, backend, ipc_root)
        verify_engine_import(python, engine, env)
        argv, effective = serve_argv(python, engine, root, port, overrides, backend=backend)
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        handle = open(log_path, "w", encoding="utf-8")
        try:
            proc = subprocess.Popen(argv, stdout=handle, stderr=subprocess.STDOUT,
                                    env=env, cwd=str(engine), start_new_session=True)
        except OSError as error:
            raise InfrastructureError(f"cannot start the server: {error}") from None
        finally:
            handle.close()
    except BaseException:
        shutil.rmtree(ipc_root, ignore_errors=True)
        raise
    proc._h3_pgid = proc.pid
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


def _ffprobe_json(path):
    proc = _media_run(
        ["ffprobe", "-v", "error", "-count_frames", "-show_entries",
         "format=duration:stream=index,codec_type,codec_name,width,height,avg_frame_rate,"
         "r_frame_rate,nb_frames,nb_read_frames,duration,sample_rate,channels,"
         "channel_layout,start_pts,duration_ts,time_base:stream_disposition=attached_pic",
         "-of", "json", str(path)],
        180, "ffprobe")
    if proc.returncode != 0 or proc.stderr.strip():
        detail = proc.stderr.decode("utf-8", "replace").strip()[:300]
        raise MediaDecodeError(f"ffprobe failed: {detail}")
    try:
        return json.loads(proc.stdout)
    except (UnicodeDecodeError, ValueError):
        raise MediaDecodeError("ffprobe returned invalid JSON") from None


def _decode_video(path):
    proc = _media_run(
        ["ffmpeg", "-nostdin", "-xerror", "-v", "error", "-protocol_whitelist", "file",
         "-err_detect", "explode", "-f", "mov", "-i", str(path),
         "-map", "0:v:0", "-an", "-f", "null", "-"],
        300, "video decode")
    if proc.returncode != 0 or proc.stderr.strip():
        detail = proc.stderr.decode("utf-8", "replace").strip()[:300]
        raise MediaDecodeError(f"video decode failed: {detail}")


def _decode_audio(path, channels):
    proc = _media_run(
        ["ffmpeg", "-nostdin", "-xerror", "-v", "error", "-protocol_whitelist", "file",
         "-err_detect", "explode", "-f", "mov", "-i", str(path),
         "-map", "0:a:0", "-vn", "-c:a", "pcm_f64le", "-f", "f64le", "pipe:1"],
        300, "audio decode")
    if proc.returncode != 0 or proc.stderr.strip():
        detail = proc.stderr.decode("utf-8", "replace").strip()[:300]
        raise MediaDecodeError(f"audio decode failed: {detail}")
    pcm = proc.stdout
    if not pcm:
        raise MediaDecodeError("decoded audio is empty")
    frame_bytes = 8 * channels
    if len(pcm) % frame_bytes:
        raise MediaDecodeError("decoded audio is not a whole number of frames")
    for (value,) in struct.iter_unpack("<d", pcm):
        if not math.isfinite(value):
            raise MediaDecodeError("decoded audio contains a non-finite sample")
    return pcm, len(pcm) // frame_bytes


def probe_mp4(path):
    info = {"exists": Path(path).exists(), "size_bytes": 0, "valid_decode": False,
            "streams": [], "has_video": False, "has_audio": False, "error": None,
            "audio_sha256": None, "audio": None, "layout": None}
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        info["error"] = "missing_or_empty"
        return info
    info["size_bytes"] = path.stat().st_size
    try:
        data = _ffprobe_json(path)
        streams = data.get("streams") or []
        info["streams"] = streams
        videos = [stream for stream in streams if stream.get("codec_type") == "video"
                  and not (stream.get("disposition") or {}).get("attached_pic")]
        audios = [stream for stream in streams if stream.get("codec_type") == "audio"]
        info["has_video"] = bool(videos)
        info["has_audio"] = bool(audios)
        if len(videos) != 1 or len(audios) != 1:
            raise MediaDecodeError("expected exactly one video and one audio stream")
        video, audio = videos[0], audios[0]
        width, height = int(video["width"]), int(video["height"])
        fps = Fraction(video["avg_frame_rate"])
        frames = int(video.get("nb_read_frames") or video.get("nb_frames") or 0)
        channels, sample_rate = int(audio["channels"]), int(audio["sample_rate"])
        channel_layout = audio.get("channel_layout") or ""
        if min(width, height, fps, frames, channels, sample_rate) <= 0:
            raise MediaDecodeError("invalid video or audio geometry")
        if not channel_layout:
            raise MediaDecodeError("audio stream has no channel layout")
        layout = {"width": width, "height": height, "fps": str(fps), "frames": frames,
                  "sample_rate": sample_rate, "channels": channels,
                  "channel_layout": channel_layout}
        info["layout"] = layout
        _decode_video(path)
        pcm, samples = _decode_audio(path, channels)
        info["audio_sha256"] = hashlib.sha256(pcm).hexdigest()
        info["audio"] = {"channels": channels, "sample_rate": sample_rate,
                         "layout": channel_layout, "samples": samples, "complete": True}
        info["valid_decode"] = True
    except MediaDecodeError as error:
        info["error"] = str(error)[:500]
        info["audio_sha256"] = None
        info["audio"] = None
        info["valid_decode"] = False
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        info["error"] = str(error)[:500]
        info["audio_sha256"] = None
        info["audio"] = None
        info["valid_decode"] = False
    return info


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
    if spec.get("num_frames") is not None:
        cmd.extend(["-F", f"num_frames={spec['num_frames']}"])
    if spec.get("fps") is not None:
        cmd.extend(["-F", f"fps={spec['fps']}"])
    if spec.get("quality") is not None:
        cmd.extend(["-F", f"quality={spec['quality']}"])
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        raise InfrastructureError("curl is not installed") from None
    elapsed = time.perf_counter() - t0
    http_code = None
    for line in proc.stdout.splitlines():
        if line.startswith("__HTTP_CODE__:"):
            try:
                http_code = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
    if proc.returncode != 0:
        raise InfrastructureError(
            f"HTTP request failed with curl exit {proc.returncode}: {proc.stderr.strip()[:300]}")
    if http_code is None:
        raise InfrastructureError("HTTP response did not report a status code")
    record = {"e2e_s": round(elapsed, 4), "rc": proc.returncode, "http_code": http_code,
              "stderr": proc.stderr.strip()[:500]}
    if http_code == 200:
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
    return run_request(port, output, scenario(name), timeout=timeout)


def ffmpeg_metric(reference, candidate, filter_name, pattern):
    proc = _media_run(
        ["ffmpeg", "-nostdin", "-xerror", "-v", "info", "-protocol_whitelist", "file",
         "-err_detect", "explode", "-f", "mov", "-i", str(reference), "-i", str(candidate),
         "-lavfi", f"[0:v][1:v]{filter_name}", "-an", "-f", "null", "-"],
        600, f"{filter_name} comparison")
    if proc.returncode != 0:
        raise InfrastructureError(f"{filter_name} comparison failed")
    stderr = proc.stderr.decode("utf-8", "replace")
    match = pattern.search(stderr)
    if not match:
        raise InfrastructureError(f"{filter_name} produced no score")
    value = match.group(1)
    if value == "inf":
        return "inf"
    number = float(value)
    if not math.isfinite(number):
        raise InfrastructureError(f"{filter_name} produced a non-finite score")
    if filter_name == "ssim" and not -1 <= number <= 1:
        raise InfrastructureError("ssim produced an out-of-range score")
    return number


def _json_metric(value, *, allow_inf):
    if allow_inf and value == "inf":
        return "inf"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if allow_inf and math.isinf(value) and value > 0:
            return "inf"
        if math.isfinite(value):
            return float(value)
    raise InfrastructureError(f"invalid media score: {value!r}")


def quality_check(output, engine, model, port, tier, reference_doc, reference_dir,
                  health_timeout, python, *, backend=None, devices=None):
    """Run every scenario twice and gate determinism plus fidelity against the reference."""
    thresholds = SPEC["quality"]["tiers"][tier]
    document = {"dataset": SPEC["quality"]["dataset"], "tier": tier,
                "thresholds": thresholds, "scenarios": {}}
    reference_audio = reference_doc.get("audio_sha256")
    if not isinstance(reference_audio, dict):
        raise InfrastructureError("reference.json lacks audio_sha256")
    server = None
    try:
        server, _ = start_server(
            python, engine, model, port, output / "logs" / "quality_server.log",
            timeout_s=health_timeout, backend=backend, devices=devices)
        for name in scenario_ids():
            records = []
            paths = []
            failed = False
            for index in (1, 2):
                tag = f"quality{index}"
                record = run_scenario_once(name, port, output / "mp4", tag)
                raw_path = output / "raw" / f"{name}_quality{index}.json"
                _write_json(raw_path, {"scenario": name, "runs": [record]})
                if (not record.get("mp4", {}).get("valid_decode")
                        or record["mp4"].get("layout") != reference_doc["layouts"][name]):
                    failed = True
                    break
                records.append(record)
                paths.append(output / "mp4" / f"{tag}_{name}_run1.mp4")
            if failed:
                document["scenarios"][name] = {
                    "failure": "candidate_failure", "passed": False, "reasons": ["invalid_output"],
                    "determinism_psnr_db": None, "psnr_db": None, "ssim": None}
                continue
            reference_video = Path(reference_dir) / reference_doc["reference_videos"][name]
            reference_media = probe_mp4(reference_video)
            reference_sha = reference_audio.get(name)
            if (not isinstance(reference_sha, str)
                    or audio_digest(reference_media) != reference_sha
                    or reference_media["layout"] != reference_doc["layouts"][name]):
                raise InfrastructureError(
                    f"reference video for {name} is missing, undecodable or inconsistent")
            audio_ok = all(audio_digest(r["mp4"]) == reference_sha for r in records)
            determinism = _json_metric(
                ffmpeg_metric(paths[0], paths[1], "psnr", PSNR_RE), allow_inf=True)
            psnr = _json_metric(
                ffmpeg_metric(reference_video, paths[0], "psnr", PSNR_RE), allow_inf=True)
            ssim = _json_metric(
                ffmpeg_metric(reference_video, paths[0], "ssim", SSIM_RE), allow_inf=False)
            reasons = quality_reasons(thresholds, determinism_psnr_db=determinism,
                                      psnr_db=psnr, ssim=ssim, audio_ok=audio_ok)
            document["scenarios"][name] = {
                "reference_video": reference_doc["reference_videos"][name],
                "determinism_psnr_db": determinism,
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
    _write_json(output / "identity.json", identity)


def write_result(output, document):
    _write_json(output / "result.json", document)


def run_candidate(args):
    output = args.output_dir.resolve()
    repo = args.repo.resolve(strict=True)
    model = args.model.resolve(strict=True)
    reference = args.reference.resolve(strict=True)
    if not 1 <= args.port <= 65534:
        fail("--port must be in 1..65534")
    if args.health_timeout <= 0:
        fail("--health-timeout must be positive")
    require_media_tools()
    try:
        reference_doc = reference_static(reference)
    except ValueError as error:
        fail(str(error))
    if reference_doc["build"]["commit"] != SPEC["revision"]:
        fail("reference.json was measured for another baseline revision")
    verify_reference(reference_doc, model)
    devices = reference_doc["devices"]
    backend = _validated_devices(devices)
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
    commit = SPEC["revision"]
    with tempfile.TemporaryDirectory(prefix="h3-engine-") as temporary:
        engine = Path(temporary) / "engine"
        try:
            checkout_engine(repo, commit, patch, engine)
        except PatchError as error:
            write_result(output, static_patch_result(candidate, error.reason))
            print(f"candidate patch rejected: {error.reason}", file=sys.stderr)
            raise SystemExit(2) from None
        except RuntimeError as error:
            fail(str(error))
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
                timeout_s=args.health_timeout, overrides=overrides,
                backend=backend, devices=devices)
            (output / "raw").mkdir()
            for name in scenario_ids():
                document = run_scenario(name, args.port, output / "mp4", "measure")
                _write_json(output / "raw" / f"{name}_measure.json", document)
        finally:
            stop_server(server)
        cap = SPEC["measurement"]["cap"]
        needs_quality = all(
            (measured := scenario_measurement(output, name, reference_doc)) is not None
            and measured["median_s"] / reference_doc["e2e"][name] <= cap
            for name in scenario_ids()
        )
        if needs_quality:
            quality = quality_check(output, engine, model, args.port + 1, args.tier,
                                    reference_doc, reference, args.health_timeout,
                                    args.python, backend=backend, devices=devices)
            _write_json(output / "quality.json", quality)
        result = evaluate(output, candidate, settings)
        write_result(output, result)
        print(json.dumps(result, allow_nan=False), flush=True)
        return 0 if result["status"] == "completed" else 2


def _git_output(repo, *args):
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    return proc.returncode, proc.stdout.strip()


def run_reference(args):
    repo = args.repo.resolve(strict=True)
    model = args.model.resolve(strict=True)
    output = args.output_dir.resolve()
    if not 1 <= args.port <= 65534:
        fail("--port must be in 1..65534")
    if args.health_timeout <= 0:
        fail("--health-timeout must be positive")
    require_media_tools()
    commit = SPEC["revision"]
    code, _ = _git_output(repo, "cat-file", "-e", f"{commit}^{{commit}}")
    if code != 0:
        fail(f"--repo does not contain the pinned baseline commit {commit}")
    identity = reference_identity(model)
    devices = identity["devices"]
    backend = _validated_devices(devices)
    if output.exists():
        if not output.is_dir() or any(output.iterdir()):
            fail(f"output directory is not empty: {output}")
    else:
        output.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="h3-engine-") as temporary:
        engine = Path(temporary) / "engine"
        try:
            checkout_engine(repo, commit, b"", engine)
        except RuntimeError as error:
            fail(str(error))
        try:
            overrides = serve_overrides(engine)
        except ServeOverrideError as error:
            fail(str(error))
        server = None
        try:
            try:
                server, serve_args = start_server(
                    args.python, engine, model, args.port,
                    output / "logs" / "measure_server.log",
                    timeout_s=args.health_timeout, overrides=overrides,
                    backend=backend, devices=devices)
            except ServiceStartError as error:
                fail(str(error))
            (output / "raw").mkdir(exist_ok=True)
            for name in scenario_ids():
                document = run_scenario(name, args.port, output / "mp4", "measure")
                _write_json(output / "raw" / f"{name}_measure.json", document)
                if (document.get("failure")
                        or len(document["runs"]) != SPEC["measurement"]["runs"]):
                    fail(f"baseline measurement failed for scenario {name}")
        finally:
            stop_server(server)
    e2e = {}
    videos = {}
    audio = {}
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
        retained = output / rel
        media = probe_mp4(retained)
        if not media.get("valid_decode") or media.get("has_audio") is not True:
            fail(f"retained baseline video for {name} has no complete decoded audio")
        if not isinstance(media.get("audio_sha256"), str):
            fail(f"retained baseline video for {name} has no audio digest")
        audio[name] = media["audio_sha256"]
        layout = reference_layout(output, name, audio[name])
        if any(audio_digest(run["mp4"]) != audio[name] or run["mp4"]["layout"] != layout
               for run in (*document["warmups"], *document["runs"])):
            fail(f"unstable baseline audio or media layout for {name}")
        videos[name] = rel
    code, describe = _git_output(repo, "describe", "--always", commit)
    if code != 0 or not describe:
        describe = commit[:12]
    document = {
        "schema_version": 1,
        "e2e": e2e,
        "measured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "host": identity["host"],
        "runtime_id": identity["runtime_id"],
        "workload_sha256": identity["workload_sha256"],
        "model_revision": identity["model_revision"],
        "devices": identity["devices"],
        "build": {"commit": commit, "describe": describe},
        "serve_args": serve_args,
        "reference_videos": videos,
        "audio_sha256": audio,
        "note": ("Produced by benchmark.py on the target machine; pass this directory as "
                 "--reference to measure candidates."),
    }
    _write_json(output / "reference.json", document)
    print(json.dumps(document, indent=2, allow_nan=False), flush=True)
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
    try:
        if args.candidate:
            return run_candidate(args)
        return run_reference(args)
    except (InfrastructureError, ServiceStartError) as error:
        fail(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
