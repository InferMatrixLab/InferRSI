"""Native build adapter for a frozen vLLM-Ascend serving task on Linux."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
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
_LEAF = Path("csrc/batch_matmul_transpose/op_host/tiling/tiling_data.cpp")
_EXTENSION_TARGET = "vllm_ascend_C"
_LEAF_OBJECT = f"CMakeFiles/{_EXTENSION_TARGET}.dir/{_LEAF.as_posix()}.o"


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _paths(root, *, excluded=frozenset()):
    for path in sorted(root.iterdir()):
        if path in excluded:
            continue
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError(f"Unverified build path: {path}")
        yield path
        if path.is_dir():
            yield from _paths(path, excluded=excluded)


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


def _fingerprint(config, workspace, catlass_digest, env, excluded):
    """Return an identity only for a frozen source and a verified build environment."""
    cache = config.get("native_build_cache")
    if not isinstance(cache, dict) or not env.get("SOC_VERSION"):
        return None, frozenset(), None
    pins = cache.get("toolchain_files")
    if (
        not isinstance(pins, dict)
        or any(not pins.get(name) for name in ("cann", "atb", "compiler", "torch", "torch_npu"))
        or (workspace / ".git").exists()
    ):
        return None, frozenset(), None
    try:
        runtime_only = _runtime_only(cache)
        for group in pins.values():
            if not isinstance(group, dict) or not group:
                return None, frozenset(), None
            for name, expected in group.items():
                path = Path(name)
                if not path.is_absolute() or not path.is_file() or _sha256(path) != expected:
                    return None, frozenset(), None
        inputs = {}
        for path in _paths(workspace, excluded=excluded):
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
        fingerprint = hashlib.sha256(_json(identity).encode()).hexdigest()
        leaf = inputs.get(_LEAF.as_posix())
        seed_key = None
        if (
            cache.get("incremental_batch_matmul_transpose") is True
            and env["SOC_VERSION"].startswith("ascend910_93")
            and leaf is not None
        ):
            inputs[_LEAF.as_posix()] = [None, leaf[1]]
            seed_key = hashlib.sha256(_json(identity).encode()).hexdigest()
        return fingerprint, runtime_only, seed_key
    except (OSError, ValueError, TypeError):
        return None, frozenset(), None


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


def _prepare_source(workspace, source, archive, runtime_only, excluded):
    def ignore(directory, names):
        directory = Path(directory)
        relative = directory.relative_to(workspace)
        return {
            name
            for name in names
            if directory / name in excluded or (relative / name).as_posix() in runtime_only
        }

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


def _register_and_collect(source, artifacts, attempt, env):
    package = source / "vllm_ascend"
    custom = package / _CUSTOM_OPS
    with (attempt / "native-build.log").open("ab") as log:
        check_start = monotonic()
        _ascend_command(
            [sys.executable, "-B", "-c", _REGISTRATION_CHECK],
            source=source,
            log=log,
            env={**env, "PYTHONPATH": str(source), "ASCEND_CUSTOM_OPP_PATH": str(custom)},
        )
        check_seconds = monotonic() - check_start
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
    return check_seconds


def _clean_build(workspace, source, artifacts, archive, attempt, env, runtime_only, excluded):
    started = monotonic()
    _prepare_source(workspace, source, archive, runtime_only, excluded)
    with (attempt / "native-build.log").open("ab") as log:
        _ascend_command(
            [sys.executable, "setup.py", "build_ext", "--inplace"],
            source=source,
            env=env,
            log=log,
        )
    check_seconds = _register_and_collect(source, artifacts, attempt, env)
    return monotonic() - started - check_seconds, check_seconds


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


def _write_record(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(_json(record) + "\n", encoding="utf-8")
    temporary.replace(path)


def _remove(path):
    if not path.is_symlink() and path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _leaf_build_tree(source):
    (build,) = (source / "build").glob("temp.*/CMakeCache.txt")
    settings = set(build.read_text(encoding="utf-8").splitlines())
    if (
        not {
            "CMAKE_GENERATOR:INTERNAL=Unix Makefiles",
            f"CMAKE_HOME_DIRECTORY:INTERNAL={source}",
            f"CMAKE_INSTALL_PREFIX:PATH={source / 'vllm_ascend'}",
        }
        <= settings
    ):
        raise ValueError("Unsupported CMake build tree for the incremental leaf")
    build = build.parent
    commands = json.loads((build / "compile_commands.json").read_text(encoding="utf-8"))
    (compile_leaf,) = (entry for entry in commands if Path(entry["file"]) == source / _LEAF)
    command = shlex.split(compile_leaf["command"])
    linked = shlex.split(
        (build / f"CMakeFiles/{_EXTENSION_TARGET}.dir/link.txt").read_text(encoding="utf-8")
    )
    if (
        Path(compile_leaf["directory"]) != build
        or "-o" not in command
        or (build / command[command.index("-o") + 1]) != build / _LEAF_OBJECT
        or _LEAF_OBJECT not in linked
        or not (build / _LEAF_OBJECT).is_file()
    ):
        raise ValueError("CMake does not bind the leaf object to the extension target")
    (extension,) = build.glob(f"{_EXTENSION_TARGET}*.so")
    return build, extension


def _seed_inventory(source):
    files = {}
    for path in sorted(source.rglob("*")):
        name = path.relative_to(source).as_posix()
        if path.is_symlink():
            if not path.resolve(strict=True).is_relative_to(source):
                raise ValueError("Incremental build state contains an external link")
            files[name] = ["link", str(path.readlink())]
        elif path.is_file():
            stat = path.stat()
            files[name] = [_sha256(path), stat.st_mode & 0o777, stat.st_mtime_ns]
        elif path.is_dir():
            files[name] = None
        else:
            raise ValueError("Incremental build state contains a special file")
    return files


def _incremental_seed(seed, key, fingerprint):
    if not seed.exists() and not seed.is_symlink():
        return None, "cache_miss"
    try:
        source = seed / "source"
        if seed.is_symlink() or source.is_symlink():
            raise ValueError("Invalid incremental source directory")
        state = json.loads((seed / "state.json").read_text(encoding="utf-8"))
        if state["key"] != key:
            return None, "incremental_inputs_changed"
        if state["fingerprint"] == fingerprint:
            return None, "cache_miss"
        if _seed_inventory(source) != state["inventory"]:
            return None, "invalid_incremental_state"
        return state["files"], "verified_incremental_state"
    except (OSError, ValueError, KeyError, TypeError):
        return None, "invalid_incremental_state"


def _record_seed(seed, key, fingerprint, files, attempt, *, full_build):
    source = seed / "source"
    try:
        _leaf_build_tree(source)
        if full_build:
            graph = (source / "csrc/build/build.ninja").read_text(encoding="utf-8")
            if "build package:" not in graph or "/batch_matmul_transpose/" in graph:
                raise ValueError("Cannot prove the leaf is independent of the ACLNN package")
        for relative in ("csrc/build", "csrc/output", "csrc/build_out"):
            _remove(source / relative)
        for path in (source / "build").glob("lib.*"):
            _remove(path)
        _write_record(
            seed / "state.json",
            {
                "fingerprint": fingerprint,
                "key": key,
                "inventory": _seed_inventory(source),
                "files": files,
            },
        )
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        with (attempt / "native-build.log").open("ab") as log:
            log.write(f"Incremental state unavailable: {error}\n".encode())


def _incremental_build(workspace, source, artifacts, attempt, env, previous_files):
    started = monotonic()
    build, extension = _leaf_build_tree(source)
    (source / _LEAF).write_bytes((workspace / _LEAF).read_bytes())
    (build / _LEAF_OBJECT).unlink()
    extension.unlink()
    (source / "vllm_ascend" / extension.name).unlink()
    jobs = max(1, int(env.get("MAX_JOBS", len(os.sched_getaffinity(0)))))
    with (attempt / "native-build.log").open("ab") as log:
        _ascend_command(
            ["cmake", "--build", build, "--parallel", str(jobs), "--target", _EXTENSION_TARGET],
            source=source,
            env=env,
            log=log,
        )
        if not (build / _LEAF_OBJECT).is_file() or not extension.is_file():
            raise ValueError("CMake did not compile and link the changed leaf")
        _ascend_command(["cmake", "--install", build], source=source, env=env, log=log)
    check_seconds = _register_and_collect(source, artifacts, attempt, env)
    current_files = _artifact_hashes(artifacts)
    if (
        extension.name not in current_files
        or current_files.keys() != previous_files.keys()
        or any(
            digest != current_files[name]
            for name, digest in previous_files.items()
            if name != extension.name
        )
    ):
        raise ValueError("Incremental build did not preserve the unaffected native artifacts")
    return monotonic() - started - check_seconds, check_seconds


def _installed_overlay(path, workspace, revision):
    stat = workspace.stat()
    identity = [str(workspace), stat.st_dev, stat.st_ino]
    record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if record.get("workspace") != identity:
        return {"workspace": identity, "revision": revision, "outputs": {}}
    if record["revision"] != revision:
        raise ValueError(
            "Native installation belongs to a different revision; use a fresh workspace"
        )
    outputs = record["outputs"]
    for name, digest in outputs.items():
        out = workspace / name
        if not out.is_relative_to(workspace / "vllm_ascend") or out.resolve() != out:
            raise ValueError(f"Unsafe installed native output: {name}")
        if not out.exists():
            continue
        if digest is None:
            verified = out.is_dir() and all(
                child.relative_to(workspace).as_posix() in outputs for child in out.iterdir()
            )
        else:
            verified = out.is_file() and _sha256(out) == digest
        if not verified:
            raise ValueError(f"Installed native output changed: {name}")
    return record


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
    if attempt.resolve().is_relative_to(workspace):
        raise ValueError("Native build evidence must be outside the source snapshot")
    root.mkdir(parents=True, exist_ok=True)

    with ExitStack() as resources:
        attempt_lock = resources.enter_context((attempt / ".native-build.lock").open("a"))
        fcntl.flock(attempt_lock, fcntl.LOCK_EX)
        validation_started = monotonic()
        overlay_path = attempt / "native-build-overlay.json"
        overlay = _installed_overlay(overlay_path, workspace, revision)
        excluded = frozenset(workspace / name for name in overlay["outputs"])
        archive = Path(config["catlass_archive"])
        catlass_digest = _sha256(archive)
        if catlass_digest != config["catlass_sha256"]:
            raise ValueError("Pinned Catlass archive differs")
        env = _build_environment(workspace)
        fingerprint, runtime_only, seed_key = _fingerprint(
            config,
            workspace,
            catlass_digest,
            env,
            excluded,
        )
        validation_seconds = monotonic() - validation_started
        build_seconds = 0.0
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
            artifacts = stage / "artifacts"
            seed = None
            previous_files = None
            if seed_key is not None:
                seed_lock = resources.enter_context((root / ".native-incremental.lock").open("a"))
                fcntl.flock(seed_lock, fcntl.LOCK_EX)
                # CANN's host-object glob skips hidden components copied from the build path.
                seed = root / "native-incremental"
                if reason != "invalid_artifacts":
                    validation_started = monotonic()
                    previous_files, reason = _incremental_seed(seed, seed_key, fingerprint)
                    validation_seconds += monotonic() - validation_started

            source = (seed if seed is not None else stage) / "source"
            build_env = {**env, "GIT_CONFIG_GLOBAL": str(source.parent / "gitconfig")}
            failed_seconds = 0.0
            if previous_files is not None:
                (seed / "state.json").unlink()
                rebuild_started = monotonic()
                try:
                    build_seconds, check_seconds = _incremental_build(
                        workspace,
                        source,
                        artifacts,
                        attempt,
                        build_env,
                        previous_files,
                    )
                    mode = "incremental_build"
                except (
                    OSError,
                    ValueError,
                    KeyError,
                    IndexError,
                    TypeError,
                    subprocess.CalledProcessError,
                ) as error:
                    failed_seconds = monotonic() - rebuild_started
                    with (attempt / "native-build.log").open("ab") as log:
                        log.write(f"Incremental build failed: {error}\n".encode())
                    reason = "incremental_build_failed"
                    _remove(artifacts)
            if mode == "full_build":
                if seed is not None:
                    _remove(seed)
                build_seconds, check_seconds = _clean_build(
                    workspace,
                    source,
                    artifacts,
                    archive,
                    attempt,
                    build_env,
                    runtime_only,
                    excluded,
                )
                build_seconds += failed_seconds
            validation_started = monotonic()
            files = _artifact_hashes(artifacts)
            if destination is not None:
                if (
                    _fingerprint(config, workspace, _sha256(archive), env, excluded)[0]
                    != fingerprint
                ):
                    raise ValueError("Native build inputs changed before publication")
                manifest = {"native_input_fingerprint": fingerprint, "files": files}
                (artifacts / "native-build.json").write_text(_json(manifest), encoding="utf-8")
                _remove(destination)
                artifacts.rename(destination)
            else:
                destination = artifacts
            if seed is not None:
                _record_seed(
                    seed, seed_key, fingerprint, files, attempt, full_build=mode == "full_build"
                )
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
        if mode == "incremental_build":
            evidence["rebuilt_targets"] = [_LEAF_OBJECT, _EXTENSION_TARGET]
        yield destination, evidence, overlay
        _write_record(attempt / f"native-build-{phase}.json", evidence)


def ensure_native_build(request, workspace, attempt):
    """Serving precheck: build or verify the native bundle and retain attempt evidence."""
    with _native_artifacts(request, workspace, attempt, "precheck") as (_, evidence, _):
        return evidence


def install_native_build(request, workspace, attempt):
    """Cold or Box service launch: install the same verified native bundle."""
    workspace = workspace.resolve()
    package = workspace / "vllm_ascend"
    with _native_artifacts(request, workspace, attempt, "launch") as (native, evidence, overlay):
        files = evidence["files"]
        outputs = overlay["outputs"]
        if any(
            digest is not None and files.get(name.removeprefix("vllm_ascend/")) != digest
            for name, digest in outputs.items()
        ):
            raise ValueError("Native bundle differs from installed outputs; use a fresh workspace")

        pending = []
        for name, digest in files.items():
            out = package / name
            relative = out.relative_to(workspace).as_posix()
            if out.resolve() != out:
                raise ValueError(f"Native build overlaps source or a symlink: {name}")
            if out.exists():
                if relative not in outputs and (
                    out.name != ".gitkeep" or not out.is_file() or _sha256(out) != digest
                ):
                    raise ValueError(f"Native build overlaps source or a symlink: {name}")
                continue
            parent = out.parent
            while not parent.exists():
                outputs[parent.relative_to(workspace).as_posix()] = None
                parent = parent.parent
            if not parent.is_dir():
                raise ValueError(f"Native build overlaps source: {name}")
            outputs[relative] = digest
            pending.append((native / name, out))

        if pending:
            # Record ownership before installing so a retry can complete missing outputs.
            _write_record(attempt / "native-build-overlay.json", overlay)
            with tempfile.TemporaryDirectory(dir=workspace.parent) as staging:
                staged = Path(staging) / "artifact"
                for source, out in pending:
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, staged)
                    os.link(staged, out)
                    staged.unlink()
        return evidence
