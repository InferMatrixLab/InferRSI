# SPDX-License-Identifier: Apache-2.0
"""Verified loopback 1P1D launcher for Qwen4-35B-A3B vLLM-Ascend Decode trials."""

import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_IMAGE_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
CLEANUP_FAILURE_EXIT_CODE = 86

IGNORED_DIRS = {
    ".deps",
    ".git",
    ".hg",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
}
IGNORED_REL_DIRS = frozenset(
    {
        "csrc/build",
        "csrc/build_cache",
        "csrc/build_out",
        "csrc/output",
        "csrc/third_party",
    }
)
IGNORED_SUFFIXES = (".pyc", ".pyo", ".so", ".o", ".a", ".egg-info", ".run")
_STRIP_PROXY_ENV = (
    "http_proxy",
    "https_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "all_proxy",
)
_STRIP_CHILD_ENV = (*_STRIP_PROXY_ENV, "VLLM_TORCH_PROFILER_DIR")
_REDACTED_ENV_KEYS = {
    "PYTHONPATH",
    "LD_LIBRARY_PATH",
    "VLLM_HOST_IP",
    "HCCL_IF_IP",
    "GLOO_SOCKET_IFNAME",
    "TP_SOCKET_IFNAME",
    "HCCL_SOCKET_IFNAME",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_assets(root: Path, manifest: dict, *, mode: str = "full") -> dict:
    """Verify local checkpoint files against the pinned ModelScope asset manifest."""
    if mode not in {"metadata", "full", "none"}:
        raise ValueError(f"Unsupported asset verification mode: {mode!r}")
    if mode == "none":
        return {
            "mode": "none",
            "model": manifest.get("model"),
            "revision": manifest.get("revision"),
            "verified_files": 0,
            "hashed_files": 0,
        }
    verified = []
    hashed_count = 0
    for entry in manifest["files"]:
        rel = entry["path"]
        path = root / rel
        if not path.is_file() or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Missing or wrong-size model asset: {rel}")
        should_hash = mode == "full" or not rel.endswith(".safetensors")
        observed_sha = None
        if should_hash:
            observed_sha = _sha256_file(path)
            if observed_sha != entry["sha256"]:
                raise ValueError(f"Model asset hash mismatch: {rel}")
            hashed_count += 1
        verified.append(
            {
                "path": rel,
                "bytes": entry["bytes"],
                "sha256": observed_sha if should_hash else "size-checked-only",
            }
        )
    return {
        "mode": mode,
        "model": manifest["model"],
        "revision": manifest["revision"],
        "verified_files": len(verified),
        "hashed_files": hashed_count,
        "files": verified,
    }


def _parse_device_spec(raw: str) -> list[str]:
    devices: list[str] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            bounds = token.split("-", 1)
            if len(bounds) != 2 or not (bounds[0].isdigit() and bounds[1].isdigit()):
                raise ValueError(f"Invalid Ascend device range: {raw!r}")
            start, end = int(bounds[0]), int(bounds[1])
            if end < start:
                raise ValueError(f"Invalid Ascend device range: {raw!r}")
            devices.extend(str(i) for i in range(start, end + 1))
        elif token.isdigit():
            devices.append(str(int(token)))
        else:
            raise ValueError(f"Invalid Ascend device id: {raw!r}")
    if len(set(devices)) != len(devices):
        raise ValueError(f"Duplicate Ascend device id: {raw!r}")
    return devices


def resolve_pd_visible_devices(
    prefill_count: int,
    decode_count: int,
    env: dict[str, str],
    *,
    prefill_devices: str | None = None,
    decode_devices: str | None = None,
) -> dict:
    """Split caller-managed Ascend NPU allocation cleanly into disjoint P and D sets."""
    total_expected = prefill_count + decode_count
    rt_raw = env.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    vis_raw = env.get("ASCEND_VISIBLE_DEVICES", "").strip()
    if prefill_devices is not None or decode_devices is not None:
        if not prefill_devices or not decode_devices:
            raise ValueError("Both --prefill-devices and --decode-devices must be provided")
        p_devs = _parse_device_spec(prefill_devices)
        d_devs = _parse_device_spec(decode_devices)
        if len(p_devs) != prefill_count:
            raise ValueError(
                f"Prefill requires {prefill_count} Ascend NPU(s); got {len(p_devs)}"
            )
        if len(d_devs) != decode_count:
            raise ValueError(
                f"Decode requires {decode_count} Ascend NPU(s); got {len(d_devs)}"
            )
        if set(p_devs) & set(d_devs):
            raise ValueError("Prefill and Decode Ascend device sets must be disjoint")
        if rt_raw:
            rt_devs = _parse_device_spec(rt_raw)
            if len(rt_devs) != total_expected or (set(p_devs) | set(d_devs)) != set(rt_devs):
                raise ValueError(
                    "Explicit --prefill-devices and --decode-devices must partition "
                    "ASCEND_RT_VISIBLE_DEVICES"
                )
        elif vis_raw:
            vis_devs = _parse_device_spec(vis_raw)
            logical = [str(i) for i in range(len(vis_devs))]
            if len(vis_devs) != total_expected or (set(p_devs) | set(d_devs)) != set(logical):
                raise ValueError(
                    "Explicit --prefill-devices and --decode-devices must partition "
                    "the logical devices exposed by ASCEND_VISIBLE_DEVICES"
                )
        return {
            "source": "explicit_role_devices",
            "count": total_expected,
            "prefill_rt_devices": ",".join(p_devs),
            "decode_rt_devices": ",".join(d_devs),
        }

    if rt_raw:
        all_devs = _parse_device_spec(rt_raw)
        if len(all_devs) != total_expected:
            raise ValueError(
                f"Profile requires {total_expected} Ascend NPU(s); "
                f"ASCEND_RT_VISIBLE_DEVICES has {len(all_devs)}"
            )
        return {
            "source": "ASCEND_RT_VISIBLE_DEVICES",
            "count": total_expected,
            "prefill_rt_devices": ",".join(all_devs[:prefill_count]),
            "decode_rt_devices": ",".join(all_devs[prefill_count:]),
        }
    if vis_raw:
        vis_devs = _parse_device_spec(vis_raw)
        if len(vis_devs) != total_expected:
            raise ValueError(
                f"Profile requires {total_expected} Ascend NPU(s); "
                f"ASCEND_VISIBLE_DEVICES has {len(vis_devs)}"
            )
        logical = [str(i) for i in range(total_expected)]
        return {
            "source": "ASCEND_VISIBLE_DEVICES",
            "count": total_expected,
            "prefill_rt_devices": ",".join(logical[:prefill_count]),
            "decode_rt_devices": ",".join(logical[prefill_count:]),
        }
    raise ValueError(
        f"Set ASCEND_RT_VISIBLE_DEVICES or ASCEND_VISIBLE_DEVICES for {total_expected} NPU(s), "
        "or pass both --prefill-devices and --decode-devices"
    )


def hash_source_tree(source_dir: Path) -> dict:
    """Compute a deterministic SHA256 digest over Python/C++/config files in vllm-ascend."""
    root = Path(source_dir).resolve()
    if not root.is_dir():
        raise ValueError("vllm-ascend source directory not found")
    pkg_dir = root / "vllm_ascend"
    if not pkg_dir.is_dir():
        raise ValueError("Expected a vllm-ascend checkout containing vllm_ascend/")
    tree_hash = hashlib.sha256()
    file_count = 0
    total_bytes = 0
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            if dirname in IGNORED_DIRS or dirname.endswith(".egg-info"):
                continue
            child_rel = dirname if rel_dir == "." else f"{rel_dir}/{dirname}"
            if child_rel in IGNORED_REL_DIRS:
                continue
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            if name.endswith(IGNORED_SUFFIXES):
                continue
            path = Path(dirpath) / name
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            data = path.read_bytes()
            tree_hash.update(rel.encode("utf-8"))
            tree_hash.update(b"\0")
            tree_hash.update(hashlib.sha256(data).digest())
            file_count += 1
            total_bytes += len(data)
    git_head = None
    git_dirty = None
    if (root / ".git").exists() and shutil.which("git"):
        try:
            head = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if head.returncode == 0:
                git_head = head.stdout.strip()
            status = subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if status.returncode == 0:
                git_dirty = bool(status.stdout.strip())
        except OSError:
            pass
    return {
        "source_tree_sha256": tree_hash.hexdigest(),
        "file_count": file_count,
        "total_bytes": total_bytes,
        "git_head": git_head,
        "git_dirty": git_dirty,
    }


def _runtime_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for pkg in ("vllm", "vllm-ascend", "torch", "torch-npu", "transformers", "mooncake"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def _validate_image_digest(image_digest: str) -> str:
    if not isinstance(image_digest, str) or not _IMAGE_DIGEST_RE.fullmatch(image_digest):
        raise ValueError("image_digest must be an immutable sha256:<64-hex> digest")
    return image_digest


def resolve_final_max_model_len(serve_args: list[str]) -> int | None:
    resolved: int | None = None
    idx = 0
    while idx < len(serve_args):
        token = str(serve_args[idx])
        if token in {"--max-model-len", "--max_model_len"}:
            if idx + 1 >= len(serve_args):
                raise ValueError("Missing value after --max-model-len")
            raw = str(serve_args[idx + 1])
            if not raw.isdigit() or int(raw) < 128:
                raise ValueError(f"Invalid --max-model-len value: {raw!r}")
            resolved = int(raw)
            idx += 2
            continue
        if token.startswith(("--max-model-len=", "--max_model_len=")):
            raw = token.split("=", 1)[1]
            if not raw.isdigit() or int(raw) < 128:
                raise ValueError(f"Invalid --max-model-len value: {raw!r}")
            resolved = int(raw)
        idx += 1
    return resolved


def _apply_max_model_len(serve_args: list[str], max_model_len: int | None) -> list[str]:
    args = list(serve_args)
    if max_model_len is None:
        return args
    if type(max_model_len) is not int or max_model_len < 128:
        raise ValueError("max_model_len must be an integer >= 128")
    updated: list[str] = []
    replaced = False
    idx = 0
    while idx < len(args):
        if args[idx] == "--max-model-len" and idx + 1 < len(args):
            updated.extend(["--max-model-len", str(max_model_len)])
            replaced = True
            idx += 2
        else:
            updated.append(args[idx])
            idx += 1
    if not replaced:
        updated.extend(["--max-model-len", str(max_model_len)])
    return updated


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _probe_host(bind_host: str) -> str:
    return "127.0.0.1" if bind_host in {"0.0.0.0", "::", ""} else bind_host


def _url_host(host: str) -> str:
    return f"[{host}]" if ":" in host and not host.startswith("[") else host


def _port_is_listening(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _write_json_atomic_new(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing path: {path}")
    tmp = path.parent / f".{path.name}.{os.getpid()}.{os.urandom(4).hex()}.tmp"
    try:
        with tmp.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        try:
            os.link(tmp, path)
        except OSError:
            if path.exists():
                raise FileExistsError(f"Refusing to overwrite existing path: {path}")
            os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _session_attestation_digest(
    launch_session_id: str,
    prefill_pid: int,
    decode_pid: int,
    proxy_pid: int,
    proxy_port: int,
    prefill_port: int,
    decode_port: int,
    challenge: str,
) -> str:
    payload = (
        f"{launch_session_id}:{prefill_pid}:{decode_pid}:{proxy_pid}:"
        f"{proxy_port}:{prefill_port}:{decode_port}:{challenge}"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _start_session_attestation_server(
    *,
    bind_host: str,
    probe_host: str,
    proxy_port: int,
    prefill_port: int,
    decode_port: int,
    launch_session_id: str,
    procs: dict[str, subprocess.Popen],
) -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    class SessionHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path != "/session":
                self.send_response(404)
                self.end_headers()
                return
            challenge = urllib.parse.parse_qs(parsed.query).get("challenge", [""])[0].strip()
            if not 8 <= len(challenge) <= 128 or any(ch.isspace() for ch in challenge):
                self.send_response(400)
                self.end_headers()
                return
            alive_map = {role: proc.poll() is None for role, proc in procs.items()}
            if not all(alive_map.values()):
                body = json.dumps({"all_alive": False, "roles_alive": alive_map}).encode("utf-8")
                self.send_response(410)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            p_pid = procs["prefill"].pid
            d_pid = procs["decode"].pid
            proxy_pid = procs["proxy"].pid
            body = json.dumps(
                {
                    "launch_session_id": launch_session_id,
                    "launch_pids": {
                        "prefill": p_pid,
                        "decode": d_pid,
                        "proxy": proxy_pid,
                    },
                    "bind_host": bind_host,
                    "proxy_port": proxy_port,
                    "prefill_port": prefill_port,
                    "decode_port": decode_port,
                    "all_alive": True,
                    "challenge": challenge,
                    "observed_utc": _utc_now(),
                    "attestation_sha256": _session_attestation_digest(
                        launch_session_id,
                        p_pid,
                        d_pid,
                        proxy_pid,
                        proxy_port,
                        prefill_port,
                        decode_port,
                        challenge,
                    ),
                },
                allow_nan=False,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            return

    family = socket.AF_INET6 if ":" in probe_host else socket.AF_INET

    class _SessionServer(ThreadingHTTPServer):
        address_family = family
        request_queue_size = 64

    server = _SessionServer((probe_host, 0), SessionHandler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    session_port = int(server.server_address[1])
    url = f"http://{_url_host(probe_host)}:{session_port}/session"
    return server, thread, url


def probe_models_endpoint(
    models_url: str, expected_model: str, timeout: float = 5.0
) -> dict | None:
    try:
        req = urllib.request.Request(models_url, headers={"Accept": "application/json"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            raw = resp.read()
    except (OSError, urllib.error.URLError, ValueError):
        return None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return None
    for entry in entries:
        if isinstance(entry, dict) and entry.get("id") == expected_model:
            max_len = entry.get("max_model_len")
            return {
                "models_url": models_url,
                "http_status": 200,
                "served_model_id": expected_model,
                "reported_max_model_len": max_len if type(max_len) is int else None,
                "models_response_sha256": hashlib.sha256(raw).hexdigest(),
            }
    return None


def probe_proxy_healthcheck(
    healthcheck_url: str, timeout: float = 5.0
) -> dict | None:
    try:
        req = urllib.request.Request(healthcheck_url, headers={"Accept": "application/json"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            raw = resp.read()
    except (OSError, urllib.error.URLError, ValueError):
        return None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("status") != "ok":
        return None
    prefill_n = payload.get("prefill_instances")
    decode_n = payload.get("decode_instances")
    if type(prefill_n) is not int or prefill_n < 1 or type(decode_n) is not int or decode_n < 1:
        return None
    return {
        "healthcheck_url": healthcheck_url,
        "http_status": 200,
        "status": "ok",
        "prefill_instances": prefill_n,
        "decode_instances": decode_n,
        "healthcheck_response_sha256": hashlib.sha256(raw).hexdigest(),
    }


def _build_kv_transfer_json(
    profile: dict, role_name: str, kv_port: int, *, comm_res_path: str | None = None
) -> str:
    role_spec = profile[role_name]
    extra: dict = {
        "prefill": {
            "dp_size": int(profile["prefill"]["parallelism"]["dp"]),
            "tp_size": int(profile["prefill"]["parallelism"]["tp"]),
            "pp_size": int(profile["prefill"]["parallelism"]["pp"]),
        },
        "decode": {
            "dp_size": int(profile["decode"]["parallelism"]["dp"]),
            "tp_size": int(profile["decode"]["parallelism"]["tp"]),
            "pp_size": int(profile["decode"]["parallelism"]["pp"]),
        },
    }
    if profile.get("kv_lease_duration") is not None:
        extra["kv_lease_duration"] = int(profile["kv_lease_duration"])
    if profile.get("pull_transfer_mode") is not None:
        extra["pull_transfer_mode"] = str(profile["pull_transfer_mode"])
    if comm_res_path:
        extra["ascend_local_comm_res_path"] = comm_res_path
    payload = {
        "kv_connector": profile["kv_connector"],
        "kv_role": role_spec["kv_role"],
        "kv_port": int(kv_port),
        "kv_connector_extra_config": extra,
    }
    if profile.get("kv_load_failure_policy") is not None:
        payload["kv_load_failure_policy"] = str(profile["kv_load_failure_policy"])
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def _mooncake_lib_dir() -> str | None:
    try:
        spec = importlib.metadata.distribution("mooncake")
        if spec is not None:
            located = spec.locate_file("mooncake")
            if Path(located).is_dir():
                return str(Path(located))
    except importlib.metadata.PackageNotFoundError:
        pass
    for entry in sys.path:
        if not entry:
            continue
        candidate = Path(entry) / "mooncake"
        if candidate.is_dir():
            return str(candidate)
    return None


def _validate_distinct_ports(ports: dict[str, int]) -> None:
    seen: set[int] = set()
    for name, port in ports.items():
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError(f"Invalid TCP port for {name}: {port!r}")
        if port in seen:
            raise ValueError(f"Duplicate TCP port across 1P1D endpoints: {port}")
        seen.add(port)


def build_launch_spec(
    *,
    task_root: Path,
    model_path: str,
    host: str,
    proxy_port: int,
    prefill_port: int,
    decode_port: int,
    prefill_kv_port: int,
    decode_kv_port: int,
    profile_name: str,
    vllm_ascend_dir: Path,
    verify_mode: str,
    allow_remote_model: bool,
    prefill_extra_serve_args: list[str],
    decode_extra_serve_args: list[str],
    base_env: dict[str, str],
    image_digest: str,
    proxy_workers: int = 2,
    local_ip: str = "127.0.0.1",
    nic_name: str | None = None,
    comm_res_path: str | None = None,
    prefill_devices: str | None = None,
    decode_devices: str | None = None,
    max_model_len: int | None = None,
    allow_unverified_profile: bool = False,
    dry_run: bool = False,
) -> tuple[dict[str, list[str]], dict[str, dict[str, str]], dict]:
    _validate_image_digest(image_digest)
    if type(proxy_workers) is not int or proxy_workers < 1:
        raise ValueError("proxy_workers must be a positive integer")
    _validate_distinct_ports(
        {
            "proxy_port": proxy_port,
            "prefill_port": prefill_port,
            "decode_port": decode_port,
            "prefill_kv_port": prefill_kv_port,
            "decode_kv_port": decode_kv_port,
        }
    )
    task = json.loads((task_root / "task.json").read_text(encoding="utf-8"))
    profiles = task["hardware_profiles"]
    if profile_name not in profiles:
        raise ValueError(f"Unknown hardware profile {profile_name!r}; expected {sorted(profiles)}")
    profile = profiles[profile_name]
    if profile.get("status") == "reserved_unverified" and not allow_unverified_profile:
        raise ValueError(
            f"Hardware profile {profile_name!r} is reserved_unverified; "
            "pass --allow-unverified-profile to opt in for experimental bring-up"
        )

    allocation = resolve_pd_visible_devices(
        int(profile["prefill_devices"]),
        int(profile["decode_devices"]),
        base_env,
        prefill_devices=prefill_devices,
        decode_devices=decode_devices,
    )

    manifest = json.loads((task_root / "model-assets.json").read_text(encoding="utf-8"))
    model_dir = Path(model_path)
    if model_dir.is_dir():
        resolved_model = str(model_dir.resolve())
        if verify_mode != "none" and profile.get("model") != manifest.get("model"):
            raise ValueError(
                f"Pinned model-assets.json covers {manifest.get('model')!r}, not "
                f"profile {profile_name!r} model {profile.get('model')!r}; pass "
                "--verify-assets none until a manifest for that model is pinned"
            )
        assets = verify_assets(model_dir.resolve(), manifest, mode=verify_mode)
        use_modelscope = False
    elif allow_remote_model:
        resolved_model = model_path
        assets = verify_assets(Path("."), manifest, mode="none")
        use_modelscope = True
    else:
        raise ValueError(
            "Local --model-path directory not found (pass --allow-remote-model for remote IDs)"
        )

    resolved_src = Path(vllm_ascend_dir).resolve()
    source_identity = hash_source_tree(resolved_src)
    proxy_relpath = profile["proxy"]["script_relpath"]
    proxy_script = (resolved_src / proxy_relpath).resolve()
    if not proxy_script.is_file():
        raise ValueError(f"Missing PD proxy script under vllm-ascend checkout: {proxy_relpath}")
    proxy_script_sha256 = _sha256_file(proxy_script)

    existing_pp = base_env.get("PYTHONPATH", "")
    pp_value = f"{resolved_src}{os.pathsep}{existing_pp}" if existing_pp else str(resolved_src)
    mooncake_dir = _mooncake_lib_dir()
    existing_ld = base_env.get("LD_LIBRARY_PATH", "")
    ld_value = (
        f"{mooncake_dir}{os.pathsep}{existing_ld}"
        if mooncake_dir and existing_ld
        else (mooncake_dir or existing_ld)
    )

    def _build_role_env(role_name: str, rt_devices: str) -> dict[str, str]:
        env_ov = dict(profile[role_name]["env"])
        env_ov["ASCEND_RT_VISIBLE_DEVICES"] = rt_devices
        env_ov["PYTHONPATH"] = pp_value
        if ld_value:
            env_ov["LD_LIBRARY_PATH"] = ld_value
        if local_ip:
            env_ov["VLLM_HOST_IP"] = local_ip
            env_ov["HCCL_IF_IP"] = local_ip
        if nic_name:
            env_ov["GLOO_SOCKET_IFNAME"] = nic_name
            env_ov["TP_SOCKET_IFNAME"] = nic_name
            env_ov["HCCL_SOCKET_IFNAME"] = nic_name
        if use_modelscope:
            env_ov["VLLM_USE_MODELSCOPE"] = "True"
        return env_ov

    prefill_env = _build_role_env("prefill", allocation["prefill_rt_devices"])
    decode_env = _build_role_env("decode", allocation["decode_rt_devices"])
    proxy_env = {"PYTHONPATH": pp_value}

    vllm_bin = shutil.which("vllm", path=base_env.get("PATH"))
    if vllm_bin is None:
        sibling = Path(sys.executable).with_name("vllm")
        vllm_bin = str(sibling) if sibling.is_file() else "vllm"

    verified_limit = profile.get("verified_max_model_len")

    def _build_role_args(
        role_name: str, kv_port: int, extra_args: list[str]
    ) -> tuple[list[str], int | None]:
        base_args = profile[role_name]["serve_args"]
        for arg in extra_args:
            option = str(arg).partition("=")[0].replace("_", "-")
            if (
                (option.startswith("--prof") and "--profiler-config".startswith(option))
                or option.startswith("--profiler-config.")
            ):
                raise ValueError(f"The hardware profile fixes {role_name} --profiler-config")
        serve_args = _apply_max_model_len(base_args, max_model_len)
        serve_args.extend(
            [
                "--kv-transfer-config",
                _build_kv_transfer_json(
                    profile, role_name, kv_port, comm_res_path=comm_res_path
                ),
            ]
        )
        serve_args.extend(extra_args)
        resolved_len = resolve_final_max_model_len(serve_args)
        if (
            verified_limit is not None
            and resolved_len is not None
            and resolved_len > int(verified_limit)
            and not allow_unverified_profile
        ):
            raise ValueError(
                f"Resolved {role_name} --max-model-len {resolved_len} exceeds configured limit "
                f"{verified_limit} for profile {profile_name!r}; pass "
                "--allow-unverified-profile to opt in"
            )
        return serve_args, resolved_len

    prefill_args, prefill_max_len = _build_role_args(
        "prefill", prefill_kv_port, prefill_extra_serve_args
    )
    decode_args, decode_max_len = _build_role_args(
        "decode", decode_kv_port, decode_extra_serve_args
    )

    probe = _probe_host(host)
    proxy_args = [
        "--host",
        host,
        "--port",
        str(proxy_port),
        "--prefiller-hosts",
        probe,
        "--prefiller-ports",
        str(prefill_port),
        "--decoder-hosts",
        probe,
        "--decoder-ports",
        str(decode_port),
        "--workers",
        str(proxy_workers),
    ]

    commands = {
        "prefill": [
            vllm_bin,
            "serve",
            resolved_model,
            "--host",
            host,
            "--port",
            str(prefill_port),
            *prefill_args,
        ],
        "decode": [
            vllm_bin,
            "serve",
            resolved_model,
            "--host",
            host,
            "--port",
            str(decode_port),
            *decode_args,
        ],
        "proxy": [sys.executable, str(proxy_script), *proxy_args],
    }
    envs = {"prefill": prefill_env, "decode": decode_env, "proxy": proxy_env}

    identity = {
        "schema_version": 1,
        "launch_mode": "dry_run" if dry_run else "live",
        "launch_session_id": None,
        "session_attestation_url": None,
        "launch_pids": None,
        "launch_started_utc": None,
        "ready_at_utc": None,
        "readiness": None,
        "task_id": task["id"],
        "task_sha256": hashlib.sha256((task_root / "task.json").read_bytes()).hexdigest(),
        "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "profile": profile_name,
        "profile_status": profile["status"],
        "allow_unverified_profile": bool(allow_unverified_profile),
        "image_digest": image_digest,
        "kv_connector": profile["kv_connector"],
        "served_model_name": profile["served_model_name"],
        "devices": int(profile["devices"]),
        "prefill_devices": int(profile["prefill_devices"]),
        "decode_devices": int(profile["decode_devices"]),
        "device_allocation_source": allocation["source"],
        "resolved_max_model_len": {
            "prefill": prefill_max_len,
            "decode": decode_max_len,
        },
        "model_source": "remote_id" if use_modelscope else "local_directory",
        "model_assets": {
            "mode": assets["mode"],
            "model": assets["model"],
            "revision": assets["revision"],
            "verified_files": assets["verified_files"],
            "hashed_files": assets["hashed_files"],
        },
        "vllm_ascend_source": source_identity,
        "proxy_mode": "external_script",
        "proxy_implementation": proxy_relpath,
        "proxy_script_relpath": proxy_relpath,
        "proxy_script_sha256": proxy_script_sha256,
        "proxy_workers": proxy_workers,
        "runtime_packages": _runtime_versions(),
        "prefill_env_overrides": {
            k: v for k, v in sorted(prefill_env.items()) if k not in _REDACTED_ENV_KEYS
        },
        "decode_env_overrides": {
            k: v for k, v in sorted(decode_env.items()) if k not in _REDACTED_ENV_KEYS
        },
        "pythonpath_override_active": True,
        "prefill_serve_args": prefill_args,
        "decode_serve_args": decode_args,
        "bind_host": host,
        "proxy_port": proxy_port,
        "prefill_port": prefill_port,
        "decode_port": decode_port,
        "prefill_kv_port": prefill_kv_port,
        "decode_kv_port": decode_kv_port,
    }
    return commands, envs, identity


def _bind_profiler_directory(
    command: list[str], identity_output: Path, trace_dir: Path | None = None
) -> Path | None:
    """Bind only the live Decode argv. Identity retains the {trace_dir} template for parity."""
    if "--profiler-config" not in command:
        return None
    index = command.index("--profiler-config") + 1
    if index >= len(command):
        raise ValueError("Missing value after --profiler-config")
    config = json.loads(command[index])
    if not isinstance(config, dict) or config.get("torch_profiler_dir") != "{trace_dir}":
        return None
    directory = (
        Path(trace_dir)
        if trace_dir is not None
        else identity_output.with_name(identity_output.name + ".traces")
    )
    if directory.is_symlink():
        raise ValueError("Profiler trace directory cannot be a symbolic link")
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    resolved = directory.resolve()
    config["torch_profiler_dir"] = str(resolved)
    command[index] = json.dumps(config, separators=(",", ":"))
    return resolved


def _pgroup_exists(pgid: int, *, proc_root: Path = Path("/proc")) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    if not proc_root.is_dir():
        return True
    target = str(pgid)
    try:
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat_text = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
            except (FileNotFoundError, ProcessLookupError):
                continue
            except PermissionError:
                return True
            except OSError:
                continue
            rparen = stat_text.rfind(")")
            if rparen < 0:
                continue
            fields = stat_text[rparen + 2 :].split()
            if len(fields) >= 3 and fields[2] == target and fields[0] not in {"Z", "X"}:
                return True
        return False
    except OSError:
        return True


def _signal_process_tree(proc: subprocess.Popen, signum: int) -> None:
    if os.name == "posix" and proc.pid != os.getpgrp():
        try:
            os.killpg(proc.pid, signum)
            return
        except ProcessLookupError:
            return
        except OSError:
            pass
    if proc.poll() is None:
        try:
            proc.send_signal(signum)
        except OSError:
            pass


def _terminate_and_reap(
    proc: subprocess.Popen,
    timeout: float = 15.0,
    *,
    kill_timeout: float | None = None,
) -> None:
    use_pgroup = os.name == "posix" and proc.pid != os.getpgrp()
    pgid = proc.pid

    def _alive() -> bool:
        if proc.poll() is None:
            return True
        return use_pgroup and _pgroup_exists(pgid)

    if not _alive():
        return

    if use_pgroup:
        _signal_process_tree(proc, signal.SIGTERM)
    elif proc.poll() is None:
        proc.terminate()

    deadline = time.monotonic() + max(0.05, timeout)
    if proc.poll() is None:
        try:
            proc.wait(timeout=max(0.01, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    while _alive() and time.monotonic() < deadline:
        time.sleep(0.02)

    if not _alive():
        return

    if use_pgroup:
        _signal_process_tree(proc, signal.SIGKILL)
    if proc.poll() is None:
        try:
            proc.kill()
        except OSError:
            pass

    kill_grace = (
        max(0.05, kill_timeout)
        if kill_timeout is not None
        else min(5.0, max(1.0, timeout))
    )
    kill_deadline = time.monotonic() + kill_grace
    if proc.poll() is None:
        try:
            proc.wait(timeout=max(0.01, kill_deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    while _alive() and time.monotonic() < kill_deadline:
        time.sleep(0.02)

    if _alive():
        raise RuntimeError(
            f"Failed to confirm cleanup of 1P1D process group {pgid} after SIGKILL"
        )


def _child_env(base: dict[str, str], overrides: dict[str, str]) -> dict[str, str]:
    merged = {k: v for k, v in base.items() if k not in _STRIP_CHILD_ENV}
    merged.update(overrides)
    return merged


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, help="Local checkpoint dir or ModelScope ID")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--proxy-port", type=int, default=18510)
    parser.add_argument("--prefill-port", type=int, default=18511)
    parser.add_argument("--decode-port", type=int, default=18513)
    parser.add_argument("--prefill-kv-port", type=int, default=33610)
    parser.add_argument("--decode-kv-port", type=int, default=33630)
    parser.add_argument("--proxy-workers", type=int, default=2)
    parser.add_argument("--local-ip", default="127.0.0.1")
    parser.add_argument("--nic-name", default=None)
    parser.add_argument("--comm-res-path", default=None)
    parser.add_argument("--prefill-devices", default=None)
    parser.add_argument("--decode-devices", default=None)
    parser.add_argument("--profile", default="a2")
    parser.add_argument("--vllm-ascend-dir", type=Path, required=True)
    parser.add_argument("--image-digest", required=True)
    parser.add_argument("--identity-output", type=Path, required=True)
    parser.add_argument(
        "--verify-assets",
        choices=("metadata", "full", "none"),
        default="full",
    )
    parser.add_argument("--allow-remote-model", action="store_true")
    parser.add_argument("--allow-unverified-profile", action="store_true")
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--prefill-extra-serve-arg", action="append", default=[])
    parser.add_argument("--decode-extra-serve-arg", action="append", default=[])
    parser.add_argument("--ready-timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--decode-trace-dir", type=Path, default=None)
    parser.add_argument("--watch-parent-stdin", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.identity_output.exists():
        parser.error("identity-output must be a new path")
    if args.ready_timeout_seconds <= 0:
        parser.error("ready-timeout-seconds must be positive")

    root = Path(__file__).resolve().parent
    commands, envs, identity = build_launch_spec(
        task_root=root,
        model_path=args.model_path,
        host=args.host,
        proxy_port=args.proxy_port,
        prefill_port=args.prefill_port,
        decode_port=args.decode_port,
        prefill_kv_port=args.prefill_kv_port,
        decode_kv_port=args.decode_kv_port,
        profile_name=args.profile,
        vllm_ascend_dir=args.vllm_ascend_dir,
        verify_mode=args.verify_assets,
        allow_remote_model=args.allow_remote_model,
        prefill_extra_serve_args=args.prefill_extra_serve_arg,
        decode_extra_serve_args=args.decode_extra_serve_arg,
        base_env=dict(os.environ),
        image_digest=args.image_digest,
        proxy_workers=args.proxy_workers,
        local_ip=args.local_ip,
        nic_name=args.nic_name,
        comm_res_path=args.comm_res_path,
        prefill_devices=args.prefill_devices,
        decode_devices=args.decode_devices,
        max_model_len=args.max_model_len,
        allow_unverified_profile=args.allow_unverified_profile,
        dry_run=args.dry_run,
    )

    if args.dry_run:
        _write_json_atomic_new(args.identity_output, identity)
        print(
            json.dumps(
                {
                    "identity": identity,
                    "command_argv_counts": {k: len(v) for k, v in commands.items()},
                },
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
        )
        return 0

    probe_host = _probe_host(args.host)
    for role_port in (
        args.prefill_port,
        args.decode_port,
        args.proxy_port,
        args.prefill_kv_port,
        args.decode_kv_port,
    ):
        if _port_is_listening(probe_host, role_port):
            raise RuntimeError(
                f"Port {role_port} on {probe_host} is already accepting connections before launch; "
                "refusing to attach a live 1P1D launch receipt to a pre-existing server"
            )

    bound_trace_dir = _bind_profiler_directory(
        commands["decode"], args.identity_output, args.decode_trace_dir
    )
    identity_written = False
    base_env = dict(os.environ)
    procs: dict[str, subprocess.Popen] = {}
    stop_requested = [False]
    parent_gone = [False]
    watching_done = threading.Event()

    def _forward_signal(signum, _frame):
        stop_requested[0] = True
        for child in list(procs.values()):
            _signal_process_tree(child, signum)

    prev_term = signal.getsignal(signal.SIGTERM)
    prev_int = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _forward_signal)
    signal.signal(signal.SIGINT, _forward_signal)

    if args.watch_parent_stdin:
        def _watch_parent_stdin() -> None:
            try:
                while True:
                    chunk = os.read(0, 64)
                    if not chunk:
                        break
            except OSError:
                pass
            if watching_done.is_set():
                return
            parent_gone[0] = True
            stop_requested[0] = True
            if os.name == "posix":
                try:
                    os.kill(os.getpid(), signal.SIGTERM)
                except OSError:
                    pass
            else:
                for child in list(procs.values()):
                    _signal_process_tree(child, signal.SIGTERM)

        threading.Thread(target=_watch_parent_stdin, daemon=True).start()

    session_server = None
    session_thread = None
    try:
        started_utc = _utc_now()
        started_mono = time.monotonic()
        deadline = started_mono + args.ready_timeout_seconds

        popen_kwargs: dict[str, object] = {"stdin": subprocess.DEVNULL}
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        if stop_requested[0]:
            return 1
        procs["prefill"] = subprocess.Popen(
            commands["prefill"], env=_child_env(base_env, envs["prefill"]), **popen_kwargs
        )
        if stop_requested[0]:
            return 1
        procs["decode"] = subprocess.Popen(
            commands["decode"], env=_child_env(base_env, envs["decode"]), **popen_kwargs
        )

        url_host = _url_host(probe_host)
        prefill_models_url = f"http://{url_host}:{args.prefill_port}/v1/models"
        decode_models_url = f"http://{url_host}:{args.decode_port}/v1/models"
        proxy_models_url = f"http://{url_host}:{args.proxy_port}/v1/models"
        proxy_healthcheck_url = f"http://{url_host}:{args.proxy_port}/healthcheck"

        prefill_ready = None
        decode_ready = None
        while time.monotonic() < deadline and not stop_requested[0]:
            if procs["prefill"].poll() is not None:
                return procs["prefill"].returncode or 1
            if procs["decode"].poll() is not None:
                return procs["decode"].returncode or 1
            remaining = max(0.2, deadline - time.monotonic())
            if prefill_ready is None:
                prefill_ready = probe_models_endpoint(
                    prefill_models_url,
                    identity["served_model_name"],
                    timeout=min(5.0, remaining),
                )
            if decode_ready is None and not stop_requested[0]:
                decode_ready = probe_models_endpoint(
                    decode_models_url,
                    identity["served_model_name"],
                    timeout=min(5.0, remaining),
                )
            if (
                prefill_ready is not None
                and decode_ready is not None
                and procs["prefill"].poll() is None
                and procs["decode"].poll() is None
                and not stop_requested[0]
            ):
                break
            elapsed = time.monotonic() - started_mono
            time.sleep(0.2 if elapsed < 5.0 else 1.0)

        if (
            prefill_ready is None
            or decode_ready is None
            or procs["prefill"].poll() is not None
            or procs["decode"].poll() is not None
            or stop_requested[0]
        ):
            return procs["prefill"].returncode or procs["decode"].returncode or 1

        procs["proxy"] = subprocess.Popen(
            commands["proxy"], env=_child_env(base_env, envs["proxy"]), **popen_kwargs
        )
        proxy_ready = None
        while time.monotonic() < deadline and not stop_requested[0]:
            if any(p.poll() is not None for p in procs.values()):
                break
            remaining = max(0.2, deadline - time.monotonic())
            models_ok = probe_models_endpoint(
                proxy_models_url,
                identity["served_model_name"],
                timeout=min(5.0, remaining),
            )
            health_ok = (
                probe_proxy_healthcheck(
                    proxy_healthcheck_url,
                    timeout=min(5.0, max(0.2, deadline - time.monotonic())),
                )
                if models_ok is not None and not stop_requested[0]
                else None
            )
            if (
                models_ok is not None
                and health_ok is not None
                and all(p.poll() is None for p in procs.values())
                and not stop_requested[0]
            ):
                proxy_ready = dict(models_ok)
                proxy_ready["healthcheck"] = health_ok
                break
            proxy_ready = None
            elapsed = time.monotonic() - started_mono
            time.sleep(0.2 if elapsed < 5.0 else 1.0)

        if (
            proxy_ready is None
            or any(p.poll() is not None for p in procs.values())
            or stop_requested[0]
        ):
            for role in ("proxy", "prefill", "decode"):
                rc = procs[role].poll()
                if rc is not None:
                    return rc or 1
            return 1

        launch_session_id = secrets.token_hex(16)
        session_server, session_thread, session_url = _start_session_attestation_server(
            bind_host=args.host,
            probe_host=probe_host,
            proxy_port=args.proxy_port,
            prefill_port=args.prefill_port,
            decode_port=args.decode_port,
            launch_session_id=launch_session_id,
            procs=procs,
        )
        identity["launch_mode"] = "live"
        identity["launch_session_id"] = launch_session_id
        identity["session_attestation_url"] = session_url
        identity["launch_pids"] = {
            "prefill": procs["prefill"].pid,
            "decode": procs["decode"].pid,
            "proxy": procs["proxy"].pid,
        }
        identity["launch_started_utc"] = started_utc
        identity["ready_at_utc"] = _utc_now()
        identity["readiness"] = {
            "prefill": prefill_ready,
            "decode": decode_ready,
            "proxy": proxy_ready,
        }
        _write_json_atomic_new(args.identity_output, identity)
        identity_written = True

        while all(p.poll() is None for p in procs.values()) and not stop_requested[0]:
            time.sleep(0.1)

        if stop_requested[0]:
            return 1 if parent_gone[0] else 0
        for role in ("proxy", "prefill", "decode"):
            rc = procs[role].poll()
            if rc is not None:
                return rc or 1
        return 1
    finally:
        cleanup_errors: list[str] = []
        try:
            for role in ("proxy", "decode", "prefill"):
                child = procs.get(role)
                if child is not None:
                    try:
                        _terminate_and_reap(child)
                    except RuntimeError as err:
                        cleanup_errors.append(f"{role}: {err}")
        finally:
            watching_done.set()
            if session_server is not None:
                session_server.shutdown()
                session_server.server_close()
            if session_thread is not None:
                session_thread.join(timeout=2)
            signal.signal(signal.SIGTERM, prev_term)
            signal.signal(signal.SIGINT, prev_int)
            if (
                bound_trace_dir is not None
                and not identity_written
                and args.decode_trace_dir is None
            ):
                try:
                    bound_trace_dir.rmdir()
                except OSError:
                    pass
        if cleanup_errors:
            print("1P1D cleanup failed: " + "; ".join(cleanup_errors), file=sys.stderr)
            return CLEANUP_FAILURE_EXIT_CODE


if __name__ == "__main__":
    raise SystemExit(main())
