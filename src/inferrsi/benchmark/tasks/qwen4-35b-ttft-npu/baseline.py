# SPDX-License-Identifier: Apache-2.0
"""Verified loopback launcher for Qwen4-35B-A3B vLLM-Ascend serving trials."""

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
IGNORED_SUFFIXES = (".pyc", ".pyo", ".so", ".o", ".a", ".egg-info")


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


def resolve_visible_devices(expected_count: int, env: dict[str, str]) -> dict:
    """Validate caller-managed Ascend NPU allocation without hardcoding card IDs."""
    rt_raw = env.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    vis_raw = env.get("ASCEND_VISIBLE_DEVICES", "").strip()
    if rt_raw:
        rt_devices = _parse_device_spec(rt_raw)
        if len(rt_devices) != expected_count:
            raise ValueError(
                f"Profile requires {expected_count} Ascend NPU(s); "
                f"ASCEND_RT_VISIBLE_DEVICES has {len(rt_devices)}"
            )
        return {
            "source": "ASCEND_RT_VISIBLE_DEVICES",
            "count": len(rt_devices),
            "rt_visible_devices": ",".join(rt_devices),
        }
    if vis_raw:
        vis_devices = _parse_device_spec(vis_raw)
        if len(vis_devices) != expected_count:
            raise ValueError(
                f"Profile requires {expected_count} Ascend NPU(s); "
                f"ASCEND_VISIBLE_DEVICES has {len(vis_devices)}"
            )
        logical = ",".join(str(i) for i in range(expected_count))
        return {
            "source": "ASCEND_VISIBLE_DEVICES",
            "count": len(vis_devices),
            "rt_visible_devices": logical,
        }
    raise ValueError(
        f"Run inside a caller-managed {expected_count}-NPU allocation "
        "(set ASCEND_RT_VISIBLE_DEVICES or ASCEND_VISIBLE_DEVICES)"
    )


def hash_source_tree(directory: Path) -> dict:
    """Compute a deterministic source-tree digest for an editable vllm-ascend checkout."""
    root = directory.resolve()
    if not root.is_dir() or not (root / "vllm_ascend" / "__init__.py").is_file():
        raise ValueError("vllm-ascend directory must contain vllm_ascend/__init__.py")
    tree_hash = hashlib.sha256()
    file_count = 0
    total_bytes = 0
    for current, dirs, files in os.walk(root):
        dirs[:] = sorted(
            d for d in dirs if d not in IGNORED_DIRS and not d.endswith(".egg-info")
        )
        for name in sorted(files):
            if name.endswith(IGNORED_SUFFIXES):
                continue
            path = Path(current) / name
            if path.is_symlink() or not path.is_file():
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
    for pkg in ("vllm", "vllm-ascend", "torch", "torch-npu", "transformers"):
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
    launch_session_id: str, launch_pid: int, bind_port: int, challenge: str
) -> str:
    payload = f"{launch_session_id}:{launch_pid}:{bind_port}:{challenge}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _start_session_attestation_server(
    *,
    bind_host: str,
    probe_host: str,
    bind_port: int,
    launch_session_id: str,
    proc: subprocess.Popen,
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
            if proc.poll() is not None:
                body = json.dumps({"child_alive": False}).encode("utf-8")
                self.send_response(410)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = json.dumps(
                {
                    "launch_session_id": launch_session_id,
                    "launch_pid": proc.pid,
                    "bind_host": bind_host,
                    "bind_port": bind_port,
                    "child_alive": True,
                    "challenge": challenge,
                    "observed_utc": _utc_now(),
                    "attestation_sha256": _session_attestation_digest(
                        launch_session_id, proc.pid, bind_port, challenge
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


def build_launch_spec(
    *,
    task_root: Path,
    model_path: str,
    port: int,
    host: str,
    profile_name: str,
    vllm_ascend_dir: Path | None,
    verify_mode: str,
    allow_remote_model: bool,
    extra_serve_args: list[str],
    base_env: dict[str, str],
    image_digest: str,
    max_model_len: int | None = None,
    allow_unverified_profile: bool = False,
    dry_run: bool = False,
) -> tuple[list[str], dict[str, str], dict]:
    """Resolve and validate the launch command, environment, and identity metadata."""
    if not 1 <= port <= 65535:
        raise ValueError("Port must be in 1..65535")
    _validate_image_digest(image_digest)
    task = json.loads((task_root / "task.json").read_text(encoding="utf-8"))
    profiles = task["hardware_profiles"]
    if profile_name not in profiles:
        raise ValueError(f"Unknown hardware profile: {profile_name!r}")
    profile = profiles[profile_name]
    if profile.get("status") == "reserved_unverified" and not allow_unverified_profile:
        raise ValueError(
            f"Hardware profile {profile_name!r} is reserved_unverified; "
            "pass --allow-unverified-profile to opt in for experimental bring-up"
        )

    # vLLM accepts underscores in CLI option names and abbreviates long options.
    for arg in extra_serve_args:
        option = arg.partition("=")[0].replace("_", "-")
        if option.startswith("--enable") and "--enable-prefix-caching".startswith(option):
            raise ValueError("Cold-prefill TTFT requires prefix caching to stay disabled")
        if "--profiler-config" in profile["serve_args"] and (
            (option.startswith("--prof") and "--profiler-config".startswith(option))
            or option.startswith("--profiler-config.")
        ):
            raise ValueError("The hardware profile fixes --profiler-config")

    allocation = resolve_visible_devices(profile["devices"], base_env)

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

    source_identity = None
    env_overrides = dict(profile["env"])
    env_overrides["ASCEND_RT_VISIBLE_DEVICES"] = allocation["rt_visible_devices"]
    if use_modelscope:
        env_overrides["VLLM_USE_MODELSCOPE"] = "True"

    if vllm_ascend_dir is not None:
        resolved_src = vllm_ascend_dir.resolve()
        source_identity = hash_source_tree(resolved_src)
        existing_pp = base_env.get("PYTHONPATH", "")
        env_overrides["PYTHONPATH"] = (
            f"{resolved_src}{os.pathsep}{existing_pp}" if existing_pp else str(resolved_src)
        )

    vllm_bin = shutil.which("vllm", path=base_env.get("PATH"))
    if vllm_bin is None:
        sibling = Path(sys.executable).with_name("vllm")
        vllm_bin = str(sibling) if sibling.is_file() else "vllm"

    serve_args = list(profile["serve_args"])
    if max_model_len is not None:
        if type(max_model_len) is not int or max_model_len < 128:
            raise ValueError("max_model_len must be an integer >= 128")
        updated: list[str] = []
        replaced = False
        idx = 0
        while idx < len(serve_args):
            if serve_args[idx] == "--max-model-len" and idx + 1 < len(serve_args):
                updated.extend(["--max-model-len", str(max_model_len)])
                replaced = True
                idx += 2
            else:
                updated.append(serve_args[idx])
                idx += 1
        if not replaced:
            updated.extend(["--max-model-len", str(max_model_len)])
        serve_args = updated
    serve_args.extend(extra_serve_args)
    resolved_max_len = resolve_final_max_model_len(serve_args)
    verified_limit = profile.get("verified_max_model_len")
    if (
        verified_limit is not None
        and resolved_max_len is not None
        and resolved_max_len > int(verified_limit)
        and not allow_unverified_profile
    ):
        raise ValueError(
            f"Resolved --max-model-len {resolved_max_len} exceeds verified limit "
            f"{verified_limit} for profile {profile_name!r}; pass "
            "--allow-unverified-profile to opt in"
        )
    command = [
        vllm_bin,
        "serve",
        resolved_model,
        "--host",
        host,
        "--port",
        str(port),
        *serve_args,
    ]

    identity = {
        "schema_version": 1,
        "launch_mode": "dry_run" if dry_run else "live",
        "launch_session_id": None,
        "session_attestation_url": None,
        "launch_pid": None,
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
        "resolved_max_model_len": resolved_max_len,
        "served_model_name": profile["served_model_name"],
        "devices": profile["devices"],
        "device_allocation_source": allocation["source"],
        "model_source": "remote_id" if use_modelscope else "local_directory",
        "model_assets": {
            "mode": assets["mode"],
            "model": assets["model"],
            "revision": assets["revision"],
            "verified_files": assets["verified_files"],
            "hashed_files": assets["hashed_files"],
        },
        "vllm_ascend_source": source_identity,
        "runtime_packages": _runtime_versions(),
        "env_overrides": {k: v for k, v in sorted(env_overrides.items()) if k != "PYTHONPATH"},
        "pythonpath_override_active": vllm_ascend_dir is not None,
        "serve_args": serve_args,
        "bind_host": host,
        "bind_port": port,
    }
    return command, env_overrides, identity


def _bind_profiler_directory(command: list[str], identity_output: Path) -> None:
    """Bind only the live standalone argv. Box resolves the same template at launch."""
    if "--profiler-config" not in command:
        return
    index = command.index("--profiler-config") + 1
    config = json.loads(command[index])
    if config.get("torch_profiler_dir") != "{trace_dir}":
        return
    directory = identity_output.with_name(identity_output.name + ".traces")
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    config["torch_profiler_dir"] = str(directory.resolve())
    command[index] = json.dumps(config, separators=(",", ":"))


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
            f"Failed to confirm cleanup of serving process group {pgid} after SIGKILL"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, help="Local checkpoint dir or ModelScope ID")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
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
    parser.add_argument("--extra-serve-arg", action="append", default=[])
    parser.add_argument("--ready-timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--watch-parent-stdin", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.identity_output.exists():
        parser.error("identity-output must be a new path")
    if args.ready_timeout_seconds <= 0:
        parser.error("ready-timeout-seconds must be positive")

    root = Path(__file__).resolve().parent
    command, env_overrides, identity = build_launch_spec(
        task_root=root,
        model_path=args.model_path,
        port=args.port,
        host=args.host,
        profile_name=args.profile,
        vllm_ascend_dir=args.vllm_ascend_dir,
        verify_mode=args.verify_assets,
        allow_remote_model=args.allow_remote_model,
        extra_serve_args=args.extra_serve_arg,
        base_env=dict(os.environ),
        image_digest=args.image_digest,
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
                    "command_argv_count": len(command),
                    "serve_args": identity["serve_args"],
                },
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
        )
        return 0

    probe_host = _probe_host(args.host)
    if _port_is_listening(probe_host, args.port):
        raise RuntimeError(
            f"Port {args.port} on {probe_host} is already accepting connections before launch; "
            "refusing to attach a live launch receipt to a pre-existing server"
        )

    if args.profile == "a2-box":
        _bind_profiler_directory(command, args.identity_output)
    launch_env = dict(os.environ)
    launch_env.update(env_overrides)
    started_utc = _utc_now()
    popen_kwargs: dict[str, object] = {"stdin": subprocess.DEVNULL}
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    proc_ref: list[subprocess.Popen | None] = [None]
    stop_requested = [False]
    parent_gone = [False]
    watching_done = threading.Event()

    def _forward_signal(signum, _frame):
        stop_requested[0] = True
        child = proc_ref[0]
        if child is not None:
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
                child = proc_ref[0]
                if child is not None:
                    _signal_process_tree(child, signal.SIGTERM)

        threading.Thread(target=_watch_parent_stdin, daemon=True).start()

    session_server = None
    session_thread = None
    try:
        if stop_requested[0]:
            return 1
        proc = subprocess.Popen(command, env=launch_env, **popen_kwargs)
        proc_ref[0] = proc
        models_url = f"http://{_url_host(probe_host)}:{args.port}/v1/models"
        started_mono = time.monotonic()
        deadline = started_mono + args.ready_timeout_seconds
        readiness = None
        while time.monotonic() < deadline and not stop_requested[0]:
            if proc.poll() is not None:
                return proc.returncode or 1
            readiness = probe_models_endpoint(
                models_url,
                identity["served_model_name"],
                timeout=min(5.0, max(0.2, deadline - time.monotonic())),
            )
            if readiness is not None and proc.poll() is None and not stop_requested[0]:
                break
            readiness = None
            elapsed = time.monotonic() - started_mono
            time.sleep(0.2 if elapsed < 5.0 else 1.0)

        if readiness is None or proc.poll() is not None or stop_requested[0]:
            return proc.returncode or 1

        launch_session_id = secrets.token_hex(16)
        session_server, session_thread, session_url = _start_session_attestation_server(
            bind_host=args.host,
            probe_host=probe_host,
            bind_port=args.port,
            launch_session_id=launch_session_id,
            proc=proc,
        )
        identity["launch_mode"] = "live"
        identity["launch_session_id"] = launch_session_id
        identity["session_attestation_url"] = session_url
        identity["launch_pid"] = proc.pid
        identity["launch_started_utc"] = started_utc
        identity["ready_at_utc"] = _utc_now()
        identity["readiness"] = readiness
        _write_json_atomic_new(args.identity_output, identity)
        while proc.poll() is None and not stop_requested[0]:
            time.sleep(0.2)
        if stop_requested[0]:
            return 1 if parent_gone[0] else 0
        return proc.returncode or 1
    finally:
        cleanup_error: RuntimeError | None = None
        try:
            if proc_ref[0] is not None:
                _terminate_and_reap(proc_ref[0])
        except RuntimeError as err:
            cleanup_error = err
        finally:
            watching_done.set()
            if session_server is not None:
                session_server.shutdown()
                session_server.server_close()
            if session_thread is not None:
                session_thread.join(timeout=2)
            signal.signal(signal.SIGTERM, prev_term)
            signal.signal(signal.SIGINT, prev_int)
        if cleanup_error is not None:
            print(str(cleanup_error), file=sys.stderr)
            return CLEANUP_FAILURE_EXIT_CODE


if __name__ == "__main__":
    raise SystemExit(main())
