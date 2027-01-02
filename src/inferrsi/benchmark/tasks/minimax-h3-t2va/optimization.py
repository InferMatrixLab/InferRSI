# SPDX-License-Identifier: Apache-2.0
"""Frozen arguments and offline evaluation for the MiniMax-H3 T2VA HTTP task.

No device libraries are imported here. The Harness runs this module in an isolated
CPU child for validate_arguments, arguments and assess.
"""

import argparse
import ast
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import struct
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parent
MODEL_ASSETS = "model-assets.json"
TASK_FILES = ("task.json", "TASK.md", "baseline.py", "benchmark.py", "optimization.py",
              "LICENSE", "NOTICE.md", MODEL_ASSETS)
# Parse and retain the same bytes, even if model validation takes minutes.
TASK_BYTES = {name: (TASK_DIR / name).read_bytes() for name in TASK_FILES}
SPEC = json.loads(TASK_BYTES["task.json"])
PATCH_SCOPE = SPEC["scope"]
SERVE_OVERRIDE = SPEC["serve_override_file"]
DISALLOWED_SUFFIXES = (".pyc", ".pyo", ".so", ".o", ".a", ".egg-info")
STATIC_FAILURE_REASONS = frozenset({
    "invalid_patch_encoding",
    "patch_apply_failed",
    "patch_scope_violation",
    "patch_syntax_error",
    "invalid_serve_override",
})
SERVE_FLAG_KEYS = frozenset({"enforce-eager", "vae-use-tiling"})
SERVE_FIXED_KEYS = frozenset({
    "num-gpus", "usp", "ring", "text-encoder-tp-size", "vae-patch-parallel-size",
    "tensor-parallel-size",
})
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_NPU_RE = re.compile(r"^npu:[0-9]+$")
_GPU_RE = re.compile(
    r"^GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


def _validate_spec():
    assets = json.loads(TASK_BYTES[MODEL_ASSETS])
    if not isinstance(assets, dict) or not assets:
        raise ValueError("Missing model asset digests")
    for name, digest in assets.items():
        if (not name.startswith("FL2VA/") or ".." in Path(name).parts or "\\" in name
                or not isinstance(digest, str) or not _HEX64_RE.fullmatch(digest)):
            raise ValueError(f"Invalid model asset: {name!r}")
    for key in ("revision", "model_revision"):
        if not _GIT_SHA_RE.fullmatch(SPEC[key]):
            raise ValueError(f"Invalid {key}")
    backends = SPEC["serve_by_backend"]
    if SPEC["devices"] != 4 or set(backends) != {"cuda", "ascend"}:
        raise ValueError("Expected a four-device Ascend or CUDA task")
    defaults = [SPEC["serve_defaults"], *backends.values()]
    if any(not isinstance(v, str) for options in defaults for v in options.values()):
        raise ValueError("Serve defaults must be strings")
    if not set(SPEC["serve_overridable"]) <= set().union(*defaults) - SERVE_FIXED_KEYS:
        raise ValueError("Only non-topology serve options may be overridden")
    for tier in SPEC["quality"]["tiers"].values():
        for value in (tier["psnr_db"], tier["ssim"]):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Quality thresholds must be finite")
    return assets


SPEC["model_sha256"] = _validate_spec()
SCENARIOS = {item["id"]: item for item in SPEC["scenarios"]}


class PatchError(ValueError):
    def __init__(self, reason, message=None):
        super().__init__(message or reason)
        self.reason = reason


class ServeOverrideError(PatchError):
    def __init__(self, message):
        super().__init__("invalid_serve_override", message)


def sha_file(path, *, copy_to=None):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
            if copy_to is not None:
                copy_to.write(chunk)
    return digest.hexdigest()


def fixed_serve_env(backend):
    if backend != "ascend":
        return {}
    # A fixed seed does not fix TP reduction order or the attention path within FLASH_ATTN.
    return {"HCCL_DETERMINISTIC": "true", "MINDIE_SD_FA_TYPE": "ascend_laser_attention"}


def workload_sha256(backend):
    """Fingerprint the measured contract and the Ascend task implementation."""
    measured = {key: SPEC[key]
                for key in ("request", "scenarios", "serve_defaults", "serve_by_backend")
                if key in SPEC}
    if env := fixed_serve_env(backend):
        measured["serve_env"] = env
    # The runtime/protocol fix changes the Ascend task package. Keep the
    # historical CUDA fingerprint valid while forcing a fresh Ascend reference
    # whenever any evaluated task file changes.
    if backend == "ascend":
        measured["task_files"] = {
            name: hashlib.sha256(TASK_BYTES[name]).hexdigest() for name in TASK_FILES
        }
    canonical = json.dumps(measured, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def serve_defaults(backend):
    """The frozen CLI defaults for one backend; topology keys can never differ."""
    table = SPEC["serve_by_backend"]
    if backend not in table:
        raise ValueError(f"unknown backend '{backend}'; task.json declares {sorted(table)}")
    defaults, overrides = SPEC["serve_defaults"], table[backend]
    if any(defaults.get(k) != overrides[k] for k in SERVE_FIXED_KEYS & overrides.keys()):
        raise ValueError(f"backend {backend} changes the frozen card topology")
    return defaults | overrides


SERVE_OVERRIDE_CHOICES = {
    "vae-parallel-mode": frozenset({
        "tile", "batch", "spatial_shard_height", "spatial_shard_width"}),
}


def _validate_override(key, value):
    if key not in SPEC["serve_overridable"] or key in SERVE_FIXED_KEYS:
        raise ServeOverrideError(f"serve override '{key}' is not in the frozen whitelist")
    if isinstance(value, (dict, list)) or value is None:
        raise ServeOverrideError(f"serve override '{key}' must be a scalar")
    if key in SERVE_OVERRIDE_CHOICES:
        if value not in SERVE_OVERRIDE_CHOICES[key]:
            raise ServeOverrideError(
                f"serve override '{key}' must be one of {sorted(SERVE_OVERRIDE_CHOICES[key])}")
        return str(value)
    if type(value) in (bool, int) and value in (0, 1):
        return str(int(value))
    if isinstance(value, str) and value.lower() in ("0", "1", "true", "false", "yes", "no"):
        return value
    raise ServeOverrideError(f"serve override '{key}' must be a boolean or 0/1 value")


def effective_serve_args(backend, overrides=None):
    """Merge validated .h3-serve.json overrides without ever changing the card topology."""
    args = serve_defaults(backend)
    for key, value in (overrides or {}).items():
        args[key] = _validate_override(key, value)
    return args


def validate_devices(devices):
    """Require exactly SPEC['devices'] unique same-backend identities, in order."""
    if not isinstance(devices, list) or len(devices) != SPEC["devices"]:
        raise ValueError(f"devices must list exactly {SPEC['devices']} device identities")
    if any(not isinstance(item, str) or not item for item in devices):
        raise ValueError("device identities must be non-empty strings")
    if all(_NPU_RE.fullmatch(item) for item in devices):
        backend, keys = "ascend", {int(d[4:]) for d in devices}
    elif all(_GPU_RE.fullmatch(item) for item in devices):
        backend, keys = "cuda", {d.lower() for d in devices}
    else:
        raise ValueError("devices must all be npu:<id> or all be GPU UUIDs from nvidia-smi")
    if len(keys) != len(devices):
        raise ValueError("device identities must be unique")
    return backend


def metric_value(value, *, allow_inf=False):
    """Accept finite JSON numbers; quality PSNR may also be the string 'inf'."""
    if allow_inf and value == "inf":
        return math.inf
    if type(value) in (int, float) and math.isfinite(value):
        return float(value)
    expected = "a finite number" + (", or 'inf'" if allow_inf else "")
    raise ValueError(f"expected {expected}: {value!r}")


def quality_reasons(thresholds, *, determinism_psnr_db, psnr_db, ssim, audio_ok=True):
    """The single frozen quality decision shared by measurement and offline evaluation."""
    reasons = []
    if not audio_ok:
        reasons.append("audio_mismatch")
    if thresholds["require_deterministic"] and determinism_psnr_db != "inf":
        reasons.append("nondeterministic")
    if metric_value(psnr_db, allow_inf=True) < thresholds["psnr_db"]:
        reasons.append("psnr_below_threshold")
    if metric_value(ssim) < thresholds["ssim"]:
        reasons.append("ssim_below_threshold")
    return reasons


def read_patch(path):
    try:
        patch = ast.literal_eval(Path(path).read_text(encoding="utf-8"))
        if isinstance(patch, str) and (not patch or patch.startswith("diff --git ")):
            return patch.encode("utf-8")
    except (UnicodeDecodeError, SyntaxError, ValueError, RecursionError):
        pass
    raise PatchError("invalid_patch_encoding", "Expected a Git patch encoded as one string literal")


def static_patch_result(candidate, reason):
    return {"status": "candidate_failure", "verdict": "FAIL", "reason": reason,
            "candidate_sha256": sha_file(candidate), "eligible": False, "score": None}


def _allowed_patch_path(rel):
    return rel == SERVE_OVERRIDE or (
        rel.startswith(PATCH_SCOPE) and not rel.endswith(DISALLOWED_SUFFIXES)
        and not any(p == ".." or p.endswith(".egg-info") for p in Path(rel).parts))


def checkout_engine(repo, commit, patch, engine):
    """Clone the pinned revision and apply a cumulative patch to a clean checkout.

    Raises PatchError for a candidate's patch problem and RuntimeError when the
    repository or the pinned commit itself is unavailable.
    """
    if not _GIT_SHA_RE.fullmatch(str(commit)):
        raise ValueError("Invalid pinned baseline commit")
    clone = subprocess.run(
        ["git", "clone", "-q", "--no-local", "--no-checkout", "--", str(repo), str(engine)],
        capture_output=True, text=True, timeout=300, check=False)
    if clone.returncode != 0:
        raise RuntimeError(f"git clone failed: {clone.stderr.strip()}")

    def git(*args, data=None):
        return subprocess.run(["git", *args], cwd=engine, input=data, capture_output=True,
                              timeout=300, check=False)

    co = git("checkout", "--quiet", "--detach", str(commit))
    if co.returncode != 0:
        detail = co.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"git checkout of pinned commit {commit} failed: {detail}")
    if patch:
        applied = git("apply", "--index", "--whitespace=nowarn", "-", data=patch)
        if applied.returncode != 0:
            raise PatchError("patch_apply_failed")
        # Raw records already include both file modes and the name. Do not diff twice.
        raw = git("diff", "--cached", "--no-renames", "--raw", "-z")
        if raw.returncode:
            raise RuntimeError("git diff --cached --raw failed")
        if not raw.stdout:
            raise PatchError("patch_apply_failed")
        fields = iter(raw.stdout.rstrip(b"\0").split(b"\0"))
        for header, name in zip(fields, fields, strict=True):
            rel = os.fsdecode(name)
            target = engine / rel
            modes = header.removeprefix(b":").split()[:2]
            if (not _allowed_patch_path(rel) or target.is_symlink()
                    or not set(modes) <= {b"000000", b"100644", b"100755"}):
                raise PatchError("patch_scope_violation")
            if rel.endswith(".py") and target.is_file():
                try:
                    ast.parse(target.read_bytes(), filename=rel)
                except (SyntaxError, ValueError):
                    raise PatchError("patch_syntax_error") from None
    return engine


def serve_overrides(engine):
    """Return the validated <.h3-serve.json> overrides; absent file means none."""
    path = Path(engine) / SERVE_OVERRIDE
    if not path.is_file():
        return {}
    if path.is_symlink():
        raise ServeOverrideError("serve override cannot be a symlink")
    try:
        requested = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise ServeOverrideError("serve override is not valid JSON") from None
    if not isinstance(requested, dict):
        raise ServeOverrideError("serve override must be a JSON object")
    for key, value in requested.items():
        _validate_override(key, value)
    return requested


def collect_tree_hashes(root):
    root = Path(root)
    hashes = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Symbolic links are not permitted: {path}")
        if path.is_file():
            hashes[path.relative_to(root).as_posix()] = sha_file(path)
    return hashes


def reference_static(reference):
    """Validate the reference and recompute its medians without device libraries."""
    path = Path(reference) / "reference.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing reference.json in the reference directory")
    doc = json.loads(path.read_bytes())
    if not isinstance(doc, dict) or doc.get("schema_version") != 1:
        raise ValueError("Invalid reference schema")
    for key in ("host", "runtime_id", "workload_sha256", "model_revision"):
        if not isinstance(doc.get(key), str) or not doc[key]:
            raise ValueError(f"reference.json lacks provenance field {key}")
    if doc["model_revision"] != SPEC["model_revision"]:
        raise ValueError("reference.json was produced for another model revision")
    backend = validate_devices(doc.get("devices"))
    if doc.get("serve_env", {}) != fixed_serve_env(backend):
        raise ValueError("Incompatible serve_env; regenerate the reference with this task")
    if doc["workload_sha256"] != workload_sha256(backend):
        raise ValueError("reference.json was produced for another workload. "
                         "Please regenerate the reference with this task")
    if doc.get("serve_args") != serve_defaults(backend):
        raise ValueError("reference.json serve_args disagree with the frozen defaults")
    build = doc.get("build")
    if (not isinstance(build, dict) or build.get("commit") != SPEC["revision"]
            or not isinstance(build.get("describe"), str)):
        raise ValueError("reference.json lacks the pinned baseline build commit")
    for key in ("e2e", "audio_sha256", "reference_videos"):
        if not isinstance(doc.get(key), dict) or doc[key].keys() != SCENARIOS.keys():
            raise ValueError(f"reference.json needs {key} for exactly the declared scenarios")
    doc["layouts"] = {}
    for name in SCENARIOS:
        value, digest = doc["e2e"][name], doc["audio_sha256"][name]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"reference.json needs a finite positive e2e value for {name}")
        if not isinstance(digest, str) or not _HEX64_RE.fullmatch(digest):
            raise ValueError(f"reference.json needs a decoded PCM sha256 for {name}")
        rel = doc["reference_videos"][name]
        if (not isinstance(rel, str) or Path(rel).is_absolute() or ".." in Path(rel).parts
                or (reference / rel).is_symlink() or not (reference / rel).is_file()):
            raise ValueError(f"missing retained reference video for {name}")
        measured, doc["layouts"][name] = read_measurement(reference, name, digest)
        if measured is None:
            raise ValueError(f"Incomplete or unstable reference measurement for {name}")
        if measured["median_s"] != value:
            raise ValueError(f"Recorded reference timing disagrees with samples for {name}")
    return doc


def parser(*, require_reference=True):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo", required=True, type=Path)
    cli.add_argument("--model", required=True, type=Path)
    cli.add_argument("--reference", required=require_reference, type=Path,
                     help="Frozen reference directory with reference.json and retained videos")
    cli.add_argument("--tier", default=SPEC["quality"]["default_tier"],
                     choices=sorted(SPEC["quality"]["tiers"]))
    cli.add_argument("--target-speedup", type=float,
                     help="Independent geometric-mean speedup goal (>1), not a promotion threshold")
    cli.add_argument("--port", type=int, default=19700)
    cli.add_argument("--health-timeout", type=int, default=1800)
    return cli


def check_inputs(args):
    # Keep the same root through provenance, video comparison and reporting.
    if args.reference is not None:
        args.reference = args.reference.resolve()
    if args.target_speedup is not None:
        if not math.isfinite(args.target_speedup) or args.target_speedup <= 1:
            raise ValueError("--target-speedup must be finite and greater than 1")
        if not args.reference:
            raise ValueError("--target-speedup requires a candidate and a reference")
    if not 1 <= args.port <= 65534 or args.health_timeout <= 0:
        raise ValueError("--port must be in 1..65534 and --health-timeout must be positive")
    for key in ("repo", "model", "reference"):
        path = getattr(args, key)
        if path is not None and not path.is_dir():
            raise ValueError(f"--{key} must be an existing directory")
    commit = SPEC["revision"]
    rev = subprocess.run(["git", "-C", args.repo, "rev-parse", "--verify", f"{commit}^{{commit}}"],
                         capture_output=True, text=True, timeout=30)
    if rev.returncode or rev.stdout.strip() != commit:
        raise ValueError(f"--repo does not contain the pinned baseline commit {commit}")
    if args.reference:
        files = collect_tree_hashes(args.reference)
        return reference_static(args.reference), files
    return None, None


def verify_reference(reference, files):
    if not isinstance(files, dict) or not files:
        raise ValueError("Missing frozen reference files")
    if collect_tree_hashes(reference) != files:
        raise ValueError("Frozen reference changed")


def validate_arguments(arguments):
    args = parser().parse_args(arguments)
    _, files = check_inputs(args)
    verify_reference(args.reference, files)
    for name in SPEC["model_sha256"]:
        if not (args.model / name).is_file():
            raise ValueError(f"--model lacks pinned asset {name}")
    return {"repo": str(args.repo.resolve()), "model": str(args.model.resolve()),
            "reference": str(args.reference), "tier": args.tier, "port": args.port,
            "health_timeout": args.health_timeout, "target_speedup": args.target_speedup,
            "reference_files": files}


def arguments(candidate, output, settings):
    target = settings.get("target_speedup")
    return ["--candidate", str(candidate), "--output-dir", str(output),
            "--repo", settings["repo"], "--model", settings["model"],
            "--reference", settings["reference"], "--tier", settings["tier"],
            "--port", str(settings["port"]),
            "--health-timeout", str(settings["health_timeout"]),
            *(["--target-speedup", str(target)] if target is not None else [])]


def verify_task(identity=None):
    for name, data in TASK_BYTES.items():
        if (TASK_DIR / name).read_bytes() != data:
            raise ValueError("Task files changed after loading")
        if identity is not None and identity[name] != hashlib.sha256(data).hexdigest():
            raise ValueError("Evaluated task differs from the frozen task")


def verify_snapshot(output, candidate, *, expected=None):
    identity = json.loads((output / "identity.json").read_bytes())
    if not isinstance(identity, dict) or set(identity) != {"candidate.py", *TASK_FILES}:
        raise ValueError("Missing evaluated source identities")
    if expected is not None and identity != expected:
        raise ValueError("Evaluated source identity changed")
    if identity["candidate.py"] != sha_file(candidate):
        raise ValueError("Task result is bound to another candidate")
    if (output / "snapshot").is_symlink() or collect_tree_hashes(output / "snapshot") != identity:
        raise ValueError("Evaluated source snapshot changed")
    verify_task(identity)
    return identity


def verified_patch(output, candidate, *, expected=None):
    identity = verify_snapshot(output, candidate, expected=expected)
    patch = read_patch(output / "snapshot/candidate.py")
    patch_path = output / "engine.patch"
    if not patch_path.is_file() or patch_path.is_symlink() or patch_path.read_bytes() != patch:
        raise ValueError("Patch and candidate disagree")
    return identity["candidate.py"], patch


PSNR_RE = re.compile(r"average:([0-9.]+|inf)")
SSIM_RE = re.compile(r"All:([0-9.]+)")


class InfrastructureError(RuntimeError):
    """The host, tools, devices or frozen reference cannot produce a score."""


class MediaDecodeError(RuntimeError):
    """A retrieved MP4 could not be probed or fully decoded."""


def _media_run(argv, timeout, description):
    try:
        return subprocess.run(argv, capture_output=True, timeout=timeout)
    except FileNotFoundError:
        raise InfrastructureError(f"{argv[0]} is not installed") from None
    except subprocess.TimeoutExpired:
        raise InfrastructureError(f"{description} timed out") from None


def require_media_tools():
    """Fail before model loading when ffmpeg/ffprobe or the metric filters are absent."""
    for tool in ("curl", "ffprobe", "ffmpeg"):
        if not shutil.which(tool):
            raise InfrastructureError(f"{tool} is not installed")
    for command, required in [(["ffprobe", "-version"], set()),
                              (["ffmpeg", "-hide_banner", "-filters"], {b"psnr", b"ssim"}),
                              (["ffmpeg", "-hide_banner", "-encoders"], {b"pcm_f64le"})]:
        result = _media_run(command, 60, command[-1])
        if result.returncode or not required.issubset(result.stdout.split()):
            raise InfrastructureError(f"{command[0]} {command[-1]} check failed: {required}")


def _ffprobe_json(path):
    proc = _media_run(
        ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-f", "mov",
         "-count_frames", "-show_entries",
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


def _decode(path, channels):
    # One demux, two mapped outputs. Only PCM reaches stdout.
    proc = _media_run(
        ["ffmpeg", "-nostdin", "-xerror", "-v", "error", "-protocol_whitelist", "file",
         "-err_detect", "explode", "-f", "mov", "-i", str(path),
         "-map", "0:V:0", "-an", "-f", "null", "-",
         "-map", "0:a:0", "-vn", "-c:a", "pcm_f64le", "-f", "f64le", "pipe:1"],
        300, "audio/video decode")
    if proc.returncode or proc.stderr.strip():
        raise MediaDecodeError(proc.stderr.decode("utf-8", "replace")[:300] or "decode failed")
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
        pcm, samples = _decode(path, channels)
        info["audio_sha256"] = hashlib.sha256(pcm).hexdigest()
        info["audio"] = {"channels": channels, "sample_rate": sample_rate,
                         "layout": channel_layout, "samples": samples, "complete": True}
        info["valid_decode"] = True
    except (MediaDecodeError, KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        info["error"] = str(error)[:500]
    return info


def ffmpeg_metric(reference, candidate, filter_name, pattern):
    proc = _media_run(
        ["ffmpeg", "-nostdin", "-xerror", "-v", "info", "-protocol_whitelist", "file",
         "-err_detect", "explode", "-f", "mov", "-i", str(reference),
         "-protocol_whitelist", "file", "-f", "mov", "-i", str(candidate),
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


def quality_metrics(source, first, second):
    return {"determinism_psnr_db": ffmpeg_metric(first, second, "psnr", PSNR_RE),
            "psnr_db": ffmpeg_metric(source, first, "psnr", PSNR_RE),
            "ssim": ffmpeg_metric(source, first, "ssim", SSIM_RE)}


def audio_digest(mp4):
    """Return the PCM digest only when the stream and decoded layout agree."""
    if not isinstance(mp4, dict) or mp4.get("valid_decode") is not True:
        return None
    digest = mp4.get("audio_sha256")
    audio = mp4.get("audio")
    if (mp4.get("has_audio") is not True
            or not isinstance(digest, str) or not _HEX64_RE.fullmatch(digest)
            or not isinstance(audio, dict)
            or audio.get("complete") is not True
            or any(type(audio.get(key)) is not int or audio[key] <= 0
                   for key in ("channels", "sample_rate", "samples"))
            or not isinstance(audio.get("layout"), str) or not audio["layout"]):
        return None
    layout = mp4.get("layout")
    if (not isinstance(layout, dict) or layout.get("sample_rate") != audio["sample_rate"]
            or layout.get("channels") != audio["channels"]
            or layout.get("channel_layout") != audio["layout"]):
        return None
    return digest


def _check_response(record):
    if not isinstance(record, dict) or not isinstance(record.get("mp4"), dict):
        raise ValueError("Missing response evidence")
    code = record.get("http_code")
    valid = record["mp4"].get("valid_decode")
    if (type(record.get("rc")) is not int or record["rc"] != 0
            or type(code) is not int or not 100 <= code <= 599
            or type(valid) is not bool or (valid and code != 200)
            or metric_value(record.get("e2e_s")) <= 0):
        raise ValueError("Invalid response evidence")
    return valid


def _request_failures(records, stage, digest, layout):
    failures = []
    for index, record in enumerate(records, 1):
        code, media = record["http_code"], record["mp4"]
        if code != 200:
            reasons = ["http_error"]
        elif not media["valid_decode"]:
            reasons = ["decode_error"]
        else:
            reasons = []
            if media.get("layout") != layout:
                reasons.append("layout_mismatch")
            observed = audio_digest(media)
            if observed is None:
                reasons.append("invalid_audio")
            elif observed != digest:
                reasons.append("audio_mismatch")
        if reasons:
            failures.append({"stage": stage, "index": index, "http_code": code, "reasons": reasons})
    return failures


def read_measurement(output, name, digest, layout=None, clips=None):
    """Only an explicit terminal bad response can justify a shortened sample."""
    path = output / "raw" / f"{name}_measure.json"
    data = json.loads(path.read_bytes()) if clips is None else clips.document(path)
    if not isinstance(data, dict) or data.get("scenario") != name:
        raise ValueError(f"Measurement evidence does not belong to scenario {name}")
    warmups, runs = data.get("warmups"), data.get("runs")
    policy = SPEC["measurement"]
    if (not isinstance(warmups, list) or len(warmups) != policy["warmups"]
            or not isinstance(runs, list) or len(runs) > policy["runs"]):
        raise ValueError(f"Incomplete or malformed measurement for {name}")
    valid = []
    for group in ("warmups", "runs"):
        for i, record in enumerate(data[group], 1):
            valid.append(_check_response(record))
            if clips is not None:
                clips.check(f"measure_{name}_{group[:-1]}{i}.mp4", record)
    terminal = data.get("failure") == "candidate_failure" and all(valid[:-1]) and not valid[-1]
    if not terminal and (len(runs) != policy["runs"] or "failure" in data or not all(valid)):
        phase = "reference" if layout is None else "candidate"
        raise ValueError(f"Incomplete {phase} measurement for {name}")
    reference = layout is None
    if reference:
        if terminal:
            return None, layout
        first = runs[0]["mp4"]
        if audio_digest(first) != digest:
            raise ValueError(f"Invalid reference media for {name}")
        layout = first["layout"]
        request, spec = SPEC["request"], SCENARIOS[name]
        if (layout.get("width") != request["width"] or layout.get("height") != request["height"]
                or layout.get("fps") != str(spec["fps"] or 24)
                or type(layout.get("frames")) is not int or layout["frames"] <= 0
                or layout["frames"] != SPEC["quality"]["expected_frames"][name]):
            raise ValueError(f"Wrong reference video layout for {name}")
    failures = _request_failures(warmups, "warmup", digest, layout)
    failures.extend(_request_failures(runs, "run", digest, layout))
    samples = [r["e2e_s"] for r in runs]
    if failures:
        if reference:
            return None, layout
        rejected = {"failure": "candidate_failure", "request_failures": failures}
        if not terminal:
            rejected.update(raw_samples_s=samples, raw_median_s=statistics.median(samples))
        return rejected, layout
    return {"median_s": statistics.median(samples), "samples_s": samples}, layout


def quality_decision(thresholds, name, reference, records, metrics):
    """Use identical media and metric rules during measurement and offline replay."""
    layout = reference["layouts"][name]
    valid = [r["mp4"].get("valid_decode") is True and r["mp4"].get("layout") == layout
             for r in records]
    if valid in ([False], [True, False]):
        return {"failure": "candidate_failure", "determinism_psnr_db": None, "psnr_db": None,
                "ssim": None, "passed": False, "reasons": ["invalid_output"]}
    if valid != [True, True] or metrics.get("failure"):
        raise ValueError(f"Quality rejection for {name} disagrees with run evidence")
    if any(r.get("rc") != 0 or r.get("http_code") != 200 for r in records):
        raise ValueError(f"Invalid quality response for {name}")
    scores = {k: metrics.get(k) for k in ("determinism_psnr_db", "psnr_db", "ssim")}
    try:
        for key, value in scores.items():
            number = metric_value(value, allow_inf=key != "ssim")
            if not (-1 <= number <= 1 if key == "ssim" else number >= 0):
                raise ValueError(f"{key} out of range")
    except ValueError as error:
        raise ValueError(f"Invalid quality metric for {name}: {error}") from None
    audio_ok = all(audio_digest(r["mp4"]) == reference["audio_sha256"][name] for r in records)
    reasons = quality_reasons(thresholds, **scores, audio_ok=audio_ok)
    return {**scores, "passed": not reasons, "reasons": reasons}


def _checked_file(path):
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise ValueError("Missing or linked evidence")
    return path


def _verified_media(path, expected, staged=None):
    _checked_file(path)
    if staged is None:
        digest = sha_file(path)
    else:
        # FFprobe and FFmpeg reopen paths. Give them only the bytes hashed here.
        with staged.open("xb") as stream:
            digest = sha_file(path, copy_to=stream)
        staged.chmod(0o400)
        path = staged
    if digest != expected:
        raise ValueError("Retained media digest mismatch")
    return path


class _CandidateEvidence:
    """Read candidate JSON once before decoding media; never follow late arrivals."""

    def __init__(self, output, stage=None):
        self.root = output / "mp4"
        paths = [output / "identity.json", *sorted((output / "raw").glob("*.json"))]
        if (output / "quality.json").is_file():
            paths.append(output / "quality.json")
        self.documents = {_checked_file(path): path.read_bytes() for path in paths}
        self.identity = self.document(output / "identity.json")
        if not isinstance(self.identity, dict):
            raise ValueError("Invalid source identity")
        self.digests = {}
        self.stage = stage
        self.decoded = {}

    def document(self, path):
        if path not in self.documents:
            raise ValueError(f"Missing measurement evidence: {path.name}")
        return json.loads(self.documents[path])

    def check(self, filename, record):
        digest = record.get("mp4_sha256")
        if not isinstance(digest, str) or not _HEX64_RE.fullmatch(digest):
            raise ValueError("Invalid candidate media digest")
        replay = self.stage is not None and record["http_code"] == 200
        # Rehash every retained file, but keep only one copy and decode per digest.
        staged = self.stage / filename if replay and digest not in self.decoded else None
        path = _verified_media(self.root / filename, digest, staged)
        self.digests[filename] = digest
        if replay:
            if staged is not None:
                self.decoded[digest] = path, probe_mp4(path)
            path, actual = self.decoded[digest]
            fields = ("valid_decode", "layout", "audio", "audio_sha256", "has_video", "has_audio")
            if any(actual.get(k) != record["mp4"].get(k) for k in fields):
                raise ValueError("Candidate media disagrees with the recorded decode")
        return path


def check_reference_video(source, reference, name):
    media = probe_mp4(source)
    if (audio_digest(media) != reference["audio_sha256"][name]
            or media["layout"] != reference["layouts"][name]):
        raise InfrastructureError(f"Missing or inconsistent reference for {name}")


def _evaluate_quality(output, settings, reference, clips):
    tier = settings["tier"]
    doc = clips.document(output / "quality.json")
    policy = {"dataset": SPEC["quality"]["dataset"], "tier": tier,
              "thresholds": SPEC["quality"]["tiers"][tier]}
    if not isinstance(doc, dict) or any(doc.get(k) != v for k, v in policy.items()):
        raise ValueError("Quality evidence does not match the frozen policy")
    scenarios = doc.get("scenarios")
    if not isinstance(scenarios, dict) or set(scenarios) != set(SCENARIOS):
        raise ValueError("Quality evidence does not cover every scenario")
    results = {}
    for name, entry in scenarios.items():
        records, paths = [], []
        for index in (1, 2):
            path = output / "raw" / f"{name}_quality{index}.json"
            if path not in clips.documents:
                continue
            raw = clips.document(path)
            runs = raw.get("runs") if isinstance(raw, dict) else None
            if (not isinstance(runs, list) or raw.get("scenario") != name or len(runs) != 1
                    or len(records) != index - 1 or not isinstance(runs[0], dict)):
                raise ValueError(f"Invalid quality run {index} for {name}")
            _check_response(runs[0])
            paths.append(clips.check(f"quality{index}_{name}_run1.mp4", runs[0]))
            records.extend(runs)
        if not isinstance(entry, dict) or type(entry.get("passed")) is not bool:
            raise ValueError(f"Invalid quality decision for {name}")
        rel = reference["reference_videos"][name]
        if entry.get("reference_video") != rel:
            raise ValueError("Quality evidence names another reference")
        decision = quality_decision(policy["thresholds"], name, reference, records, entry)
        if clips.stage is not None:
            expected = settings["reference_files"][Path(rel).as_posix()]
            source = _verified_media(Path(settings["reference"]) / rel, expected,
                                     clips.stage / f"{name}_reference.mp4")
            check_reference_video(source, reference, name)
            if not decision.get("failure"):
                actual = quality_metrics(source, *paths)
                if not actual.items() <= decision.items():
                    raise ValueError(f"Video metrics disagree with retained clips for {name}")
        if not decision.items() <= entry.items():
            raise ValueError(f"Quality decision for {name} disagrees with its metrics")
        decision.pop("failure", None)
        if not decision["passed"]:
            failures = _request_failures(records, "quality", reference["audio_sha256"][name],
                                         reference["layouts"][name])
            if failures:
                decision["request_failures"] = failures
        results[name] = decision
    passed = all(entry["passed"] for entry in results.values())
    if doc.get("passed") is not passed:
        raise ValueError("Overall quality decision disagrees with scenario evidence")
    return {**policy, "scenarios": results, "passed": passed}


def timing_gate(output, reference, clips=None):
    scenarios, failed = {}, []
    for name in SCENARIOS:
        sample, _ = read_measurement(output, name, reference["audio_sha256"][name],
                                     reference["layouts"][name], clips)
        if "failure" in sample:
            failed.append(name)
            scenarios[name] = sample
            continue
        baseline = reference["e2e"][name]
        ratio = sample["median_s"] / baseline
        if not math.isfinite(ratio) or ratio <= 0:
            raise ValueError(f"Invalid timing ratio for {name}")
        scenarios[name] = {**sample, "baseline_s": baseline, "ratio": ratio,
                           "over_cap": ratio / SPEC["measurement"]["cap"]}
    violations = sorted(n for n, entry in scenarios.items()
                        if "failure" not in entry and entry["over_cap"] > 1)
    if failed:
        return {"scenarios": scenarios, "reason": "invalid_output_" + ",".join(sorted(failed)),
                "speedup": None, "gate_ratio": None, "violations": violations}
    gate = max(s["over_cap"] for s in scenarios.values())
    return {"scenarios": scenarios, "gate_ratio": gate, "speedup": None,
            "violations": violations,
            "reason": "cap_exceeded_" + ",".join(violations) if violations else None}


def evaluate(output, candidate, settings, *, replay=False):
    """Recompute the candidate result from retained measurement evidence."""
    output = Path(output)
    if replay:
        return _replay(output, candidate, settings)[0]
    return _evaluate(output, candidate, settings, _CandidateEvidence(output))


def _replay(output, candidate, settings):
    with tempfile.TemporaryDirectory(prefix="minimax-h3-replay-") as temporary:
        clips = _CandidateEvidence(output, Path(temporary))
        return _evaluate(output, candidate, settings, clips), clips


def _evaluate(output, candidate, settings, clips):
    if "snapshot" in settings and settings["snapshot"] != clips.identity:
        raise ValueError("Evaluated source identity changed")
    candidate_sha, patch = verified_patch(output, candidate, expected=clips.identity)
    reference = Path(settings["reference"])
    reference_doc = reference_static(reference)
    reference_files = settings.get("reference_files")
    verify_reference(reference, reference_files)
    result = {"revision": reference_doc["build"]["commit"], "candidate_sha256": candidate_sha,
              "patch_sha256": hashlib.sha256(patch).hexdigest(),
              "reference_sha256": reference_files["reference.json"], "quality_passed": None,
              **timing_gate(output, reference_doc, clips)}
    target = settings.get("target_speedup")
    if target is not None:
        if metric_value(target) <= 1:
            raise ValueError("Invalid target speedup")
        result.update(target_speedup=target, target_met=False)
    if not result["reason"]:
        quality = _evaluate_quality(output, settings, reference_doc, clips)
        result.update(quality=quality, quality_passed=quality["passed"])
        rejected = sorted(n for n, item in quality["scenarios"].items() if not item["passed"])
        if rejected:
            result["reason"] = "quality_rejected_" + ",".join(rejected)
    result["media_sha256"] = clips.digests
    if result["reason"]:
        return {**result, "status": "candidate_failure", "verdict": "FAIL",
                "score": None, "eligible": False}
    # Compare squared speedups before rounding: an exact target hit can lose a float ulp.
    squared = math.prod(Fraction(str(s["baseline_s"])) / Fraction(str(s["median_s"]))
                        for s in result["scenarios"].values())
    raw = math.sqrt(squared)
    if not math.isfinite(raw):
        raise ValueError("Invalid geometric mean")
    score = raw if patch else 1.0
    reason = "completed"
    if target is not None:
        result["target_met"] = bool(patch) and squared >= Fraction(str(target)) ** 2
        reason = "target_reached" if result["target_met"] else "target_not_reached"
    return {**result, "status": "completed", "reason": reason,
            "verdict": "PASS" if result.get("target_met", True) else "FAIL",
            "raw_speedup": raw, "score": score, "speedup": score, "eligible": score > 1}


def _reproduce_static_failure(candidate, settings):
    try:
        patch = read_patch(candidate)
        reference_doc = reference_static(Path(settings["reference"]))
        with tempfile.TemporaryDirectory(prefix="minimax-h3-patch-") as temporary:
            engine = Path(temporary) / "engine"
            checkout_engine(Path(settings["repo"]), reference_doc["build"]["commit"],
                            patch, engine)
            serve_overrides(engine)
    except PatchError as error:
        return error.reason
    return None


def assess(directory, settings, execution):
    output = Path(directory) / "measurement"
    result_path = output / "result.json"
    evidence = {}

    def inconclusive(reason):
        return {"status": "infrastructure_failure", "verdict": "INCONCLUSIVE", "reason": reason,
                "score": None, "eligible": False, "quality_passed": None,
                "evidence_files": evidence}

    if output.is_symlink() or not result_path.is_file() or result_path.is_symlink():
        return inconclusive("missing_task_result")
    try:
        raw = result_path.read_bytes()
        evidence["measurement/result.json"] = hashlib.sha256(raw).hexdigest()
        recorded = json.loads(raw)
    except (OSError, ValueError):
        return inconclusive("invalid_task_result")
    if not isinstance(recorded, dict) or not isinstance(recorded.get("reason"), str):
        return inconclusive("invalid_task_result")
    candidate = Path(directory) / "candidate.py"
    rejected = recorded.get("status") == "candidate_failure"
    expected_exit = ("failed", 2) if rejected else ("completed", 0)
    returncode = execution.get("returncode")
    matches_exit = (execution.get("status"), returncode) == expected_exit
    reason = recorded["reason"]
    if rejected and reason in STATIC_FAILURE_REASONS:
        if recorded != static_patch_result(candidate, reason) or not matches_exit:
            raise ValueError("Invalid candidate rejection record or process status mismatch")
        reproduced = _reproduce_static_failure(candidate, settings)
        if reproduced != reason:
            raise ValueError(
                f"Recorded failure {reason!r} disagrees with reproduced {reproduced!r}")
        return {**recorded, "quality_passed": None, "evidence_files": evidence}
    if type(returncode) is not int or not matches_exit:
        return inconclusive("incomplete_execution_or_task")
    try:
        data, clips = _replay(output, candidate, settings)
        if recorded != data:
            return inconclusive("result_evidence_mismatch")

        # Recheck the inputs after media replay, not just when the clips were first read.
        verify_reference(Path(settings["reference"]), settings["reference_files"])
        files = {path.relative_to(output).as_posix(): hashlib.sha256(raw).hexdigest()
                 for path, raw in clips.documents.items()}
        files.update({"mp4/" + name: digest for name, digest in data["media_sha256"].items()})
        files["result.json"] = evidence["measurement/result.json"]
        files["engine.patch"] = data["patch_sha256"]
        if any(sha_file(_checked_file(output / name)) != digest for name, digest in files.items()):
            return inconclusive("invalid_retained_evidence")
        identity = verify_snapshot(output, candidate, expected=clips.identity)
        if identity["candidate.py"] != data["candidate_sha256"]:
            return inconclusive("invalid_retained_evidence")
        files.update({"snapshot/" + name: digest for name, digest in identity.items()})
    except (OSError, ValueError, KeyError, TypeError, OverflowError, InfrastructureError):
        return inconclusive("invalid_retained_evidence")
    return {**data, "evidence_files": {"measurement/" + k: v for k, v in files.items()}}
