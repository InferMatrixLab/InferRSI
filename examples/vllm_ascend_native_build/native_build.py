"""Native build adapter for a frozen vLLM-Ascend serving task on Linux."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import monotonic

_ASCEND_ENV = (
    Path("/usr/local/Ascend/ascend-toolkit/set_env.sh"),
    Path("/usr/local/Ascend/nnal/atb/set_env.sh"),
)
_REGISTRATION_CHECK = """\
import torch
import torch_npu
import vllm_ascend.vllm_ascend_C

if not hasattr(torch.ops._C_ascend, "dispatch_ffn_combine"):
    raise RuntimeError("dispatch_ffn_combine is not registered")
"""
_CUSTOM_OPS_ROOT = Path("_cann_ops_custom")
_CUSTOM_OPS = _CUSTOM_OPS_ROOT / "vendors/custom_transformer"
_KERNEL_LIBS = ("libvllm_ascend_kernels.so", "lib64/libvllm_ascend_kernels.so")


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _paths(root):
    for path in sorted(root.iterdir()):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError(f"Unverified build path: {path}")
        yield path
        if path.is_dir():
            yield from _paths(path)


def _runtime_only(config):
    paths = config.get("runtime_only_python", [])
    if not isinstance(paths, list) or any(
        not isinstance(name, str)
        or not name.startswith("vllm_ascend/")
        or Path(name).as_posix() != name
        or Path(name).suffix != ".py"
        or ".." in Path(name).parts
        for name in paths
    ):
        raise ValueError("runtime_only_python requires exact package-relative Python paths")
    return frozenset(paths)


def _fingerprint(config, workspace, catlass_digest, env):
    """Return an identity only for a frozen source and a verified build environment."""
    cache = config.get("native_build_cache")
    if not isinstance(cache, dict) or not env.get("SOC_VERSION"):
        return None, frozenset()
    pins = cache.get("toolchain_files")
    if (
        not isinstance(pins, dict)
        or any(not pins.get(name) for name in ("cann", "atb", "compiler", "torch", "torch_npu"))
        or (workspace / ".git").exists()
    ):
        return None, frozenset()
    try:
        runtime_only = _runtime_only(cache)
        for group in pins.values():
            if not isinstance(group, dict) or not group:
                return None, frozenset()
            for name, expected in group.items():
                path = Path(name)
                if not path.is_absolute() or not path.is_file() or _sha256(path) != expected:
                    return None, frozenset()
        inputs = {}
        for path in _paths(workspace):
            name = path.relative_to(workspace).as_posix()
            if name not in runtime_only:
                inputs[name] = (
                    None if path.is_dir() else [_sha256(path), path.stat().st_mode & 0o111]
                )
        identity = {
            "recipe": _sha256(Path(__file__)),
            "source": inputs,
            "excluded": sorted(runtime_only),
            "catlass": catlass_digest,
            "ascend_env": {str(path): _sha256(path) for path in _ASCEND_ENV},
            "toolchain": pins,
            "runtime": config.get("runtime_identity"),
            "python": [sys.executable, sys.version, sysconfig.get_config_var("SOABI")],
            "env": env,
        }
        return hashlib.sha256(_json(identity).encode()).hexdigest(), runtime_only
    except (OSError, ValueError, TypeError):
        return None, frozenset()


def _artifact_hashes(directory):
    files = {
        path.relative_to(directory).as_posix(): _sha256(path)
        for path in _paths(directory)
        if path.is_file() and path != directory / "native-build.json"
    }
    extensions = [
        name for name in files if "/" not in name and Path(name).match("vllm_ascend_C*.so")
    ]
    if (
        len(extensions) != 1
        or not all(name in files for name in _KERNEL_LIBS)
        or not any(name.startswith(_CUSTOM_OPS.as_posix() + "/") for name in files)
    ):
        raise ValueError("Native artifacts lack the extension, kernel libraries or vendor package")
    return files


def _verified_cache(directory, fingerprint):
    try:
        if directory.is_symlink():
            return None
        files = _artifact_hashes(directory)
        manifest = json.loads((directory / "native-build.json").read_text(encoding="utf-8"))
        if manifest == {"native_input_fingerprint": fingerprint, "files": files}:
            return files
    except (OSError, ValueError):
        pass
    return None


def _ascend_command(argv, *, source, env, log):
    shell = (
        'set -eo pipefail; toolkit=$1; atb=$2; shift 2; source "$toolkit"; source "$atb"; exec "$@"'
    )
    subprocess.run(
        ["bash", "-c", shell, "native-build", *_ASCEND_ENV, *argv],
        cwd=source,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        check=True,
    )


def _clean_build(workspace, stage, archive, attempt, env, runtime_only):
    started = monotonic()

    def ignore(directory, names):
        relative = Path(directory).relative_to(workspace)
        return {name for name in names if (relative / name).as_posix() in runtime_only}

    source = stage / "source"
    shutil.copytree(workspace, source, ignore=ignore)
    source.chmod(source.stat().st_mode | 0o200)
    for path in source.rglob("*"):
        path.chmod(path.stat().st_mode | 0o200)
    catlass = source / "csrc/third_party/catlass"
    catlass.mkdir(parents=True)
    with tarfile.open(archive) as dependency:
        dependency.extractall(catlass, filter="data")
    if not (catlass / "include").is_dir():
        raise ValueError("Pinned Catlass headers are missing")

    env = {**env, "GIT_CONFIG_GLOBAL": str(stage / "gitconfig")}
    package = source / "vllm_ascend"
    custom = package / _CUSTOM_OPS
    with (attempt / "native-build.log").open("ab") as log:
        _ascend_command(
            [sys.executable, "setup.py", "build_ext", "--inplace"],
            source=source,
            env=env,
            log=log,
        )
        check_start = monotonic()
        _ascend_command(
            [sys.executable, "-B", "-c", _REGISTRATION_CHECK],
            source=source,
            log=log,
            env={**env, "PYTHONPATH": str(source), "ASCEND_CUSTOM_OPP_PATH": str(custom)},
        )
        check_seconds = monotonic() - check_start
    artifacts = stage / "artifacts"
    artifacts.mkdir()
    built = [
        *package.glob("vllm_ascend_C*.so"),
        *(package / name for name in _KERNEL_LIBS),
        *(path for path in (package / _CUSTOM_OPS_ROOT).rglob("*") if path.is_file()),
    ]
    for path in built:
        if not path.resolve().is_relative_to(package):
            raise ValueError("Native artifact escapes the staged package")
        out = artifacts / path.relative_to(package)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, out)
    return artifacts, monotonic() - started - check_seconds, check_seconds


def _build_environment(workspace):
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("INFERRSI_")
        and key not in {"PWD", "OLDPWD", "SHLVL", "_", "GIT_CONFIG_GLOBAL"}
    }
    # setup.py imports from its staged source, not the Executor's per-attempt overlay.
    pythonpath = []
    for entry in env.pop("PYTHONPATH", "").split(os.pathsep):
        resolved = (workspace / entry).resolve()
        if not resolved.is_relative_to(workspace):
            pythonpath.append(str(resolved))
    if pythonpath:
        env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    env.update(COMPILE_CUSTOM_KERNELS="1", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    return env


@contextmanager
def _native_artifacts(request, workspace, attempt, phase):
    import fcntl

    config = request["effective_config"]
    revision = request["revision"]
    if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", revision):
        raise ValueError("Invalid source revision for native build")
    workspace = workspace.resolve()
    root = Path(config["native_root"]).resolve()
    if root.is_relative_to(workspace):
        raise ValueError("Native build cache must be outside the source snapshot")
    root.mkdir(parents=True, exist_ok=True)

    validation_started = monotonic()
    archive = Path(config["catlass_archive"])
    catlass_digest = _sha256(archive)
    if catlass_digest != config["catlass_sha256"]:
        raise ValueError("Pinned Catlass archive differs")
    env = _build_environment(workspace)
    fingerprint, runtime_only = _fingerprint(config, workspace, catlass_digest, env)
    validation_seconds = monotonic() - validation_started
    build_seconds = 0.0
    with ExitStack() as resources:
        files = None
        destination = None
        reason = "unverified_build_inputs"
        if fingerprint is not None:
            destination = root / f"native-v1-{fingerprint}"
            lock = resources.enter_context((root / f".{fingerprint}.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX)
            validation_started = monotonic()
            files = _verified_cache(destination, fingerprint)
            validation_seconds += monotonic() - validation_started
            if files is not None:
                reason = "verified_artifacts"
            elif destination.exists() or destination.is_symlink():
                reason = "invalid_artifacts"
            else:
                reason = "cache_miss"
        mode = "cache_hit"
        if files is None:
            mode = "full_build"
            stage = Path(resources.enter_context(tempfile.TemporaryDirectory(dir=root)))
            artifacts, build_seconds, check_seconds = _clean_build(
                workspace,
                stage,
                archive,
                attempt,
                env,
                runtime_only,
            )
            validation_started = monotonic()
            files = _artifact_hashes(artifacts)
            if destination is not None:
                if _fingerprint(config, workspace, _sha256(archive), env)[0] != fingerprint:
                    raise ValueError("Native build inputs changed before publication")
                manifest = {"native_input_fingerprint": fingerprint, "files": files}
                (artifacts / "native-build.json").write_text(_json(manifest), encoding="utf-8")
                if destination.is_symlink():
                    destination.unlink()
                elif destination.is_dir():
                    shutil.rmtree(destination)
                elif destination.exists():
                    destination.unlink()
                artifacts.rename(destination)
            else:
                destination = artifacts
            validation_seconds += check_seconds + monotonic() - validation_started

        evidence = {
            "revision": revision,
            "native_input_fingerprint": fingerprint,
            "files": files,
            "build_mode": mode,
            "build_reason": reason,
            "build_seconds": build_seconds,
            "validation_seconds": validation_seconds,
        }
        yield destination, evidence
        path = attempt / f"native-build-{phase}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(_json(evidence) + "\n", encoding="utf-8")
        temporary.replace(path)


def ensure_native_build(request, workspace, attempt):
    """Serving precheck: build or verify the native bundle and retain attempt evidence."""
    with _native_artifacts(request, workspace, attempt, "precheck") as (_, evidence):
        return evidence


def install_native_build(request, workspace, attempt):
    """Cold or Box service launch: install the same verified native bundle."""
    package = workspace.resolve() / "vllm_ascend"
    with _native_artifacts(request, workspace, attempt, "launch") as (native, evidence):
        for name, digest in evidence["files"].items():
            out = package / name
            if out.resolve() != out or (
                out.exists() and (out.name != ".gitkeep" or _sha256(out) != digest)
            ):
                raise ValueError(f"Native build overlaps source or a symlink: {name}")
        for name in evidence["files"]:
            out = package / name
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(native / name, out)
        return evidence
