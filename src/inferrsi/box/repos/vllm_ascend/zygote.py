"""Opt-in Ascend Zygote server, fail-closed stale-module router, and child spawner.

Slice 1 (#1311) — self-contained inside ``src/inferrsi/box/repos/vllm_ascend/``:
- Pre-imports only a frozen heavy foundation (``DEFAULT_FROZEN_BASE_MODULES``)
  while keeping hot optimization zones (``DEFAULT_HOT_ZONE_PREFIXES``) unloaded
  and keeping ``torch.npu.is_initialized() == False`` via ``forksafe_npu``.
- Records ``preloaded_files`` and ``preloaded_modules`` from the actual live
  ``sys.modules`` snapshot after pre-import, plus ``IMPORT_MUTATED_KEYS`` so
  import-time env mutations (such as ``ASCEND_CUSTOM_OPP_PATH``) are preserved.
- Never uses ``importlib.reload()``. Any launch whose ``changed_files`` (or
  mapped worktree-relative paths / inferred modules) intersects
  ``preloaded_files`` / ``preloaded_modules``, or is unidentifiable, fails
  closed to cold spawn (Tier 3).
- Forked children synchronize ``os.setsid()`` before the parent returns ``pid``
  and ``pgid == pid``, eliminating PGID race conditions for ``OwnedLab`` and
  ``NativeHttpVllmLab``.
- Listens on an owner-only (``0700`` dir / ``0600`` socket) AF_UNIX socket with
  Linux ``SO_PEERCRED`` UID verification, generation fencing, ``SIGCHLD``
  self-pipe reaping (zero zombies), and a parent-liveness pipe watchdog.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import errno
import gc
import hashlib
import importlib
import json
import os
import runpy
import select
import signal
import socket
import struct
import sys
import threading
import time
import traceback
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX hosts
    fcntl = None  # type: ignore[assignment]

from ...kernel.context_managers import freeze_owned_heap
from .forksafe_npu import (
    ForksafeGuardHandle,
    assert_npu_uninitialized,
    install_forksafe_npu_guards,
    is_npu_initialized,
)
from .zygote_protocol import (
    DEFAULT_FROZEN_BASE_MODULES,
    DEFAULT_HOT_ZONE_PREFIXES,
    ZygotePreloadPolicy,
    recv_frame,
    send_frame,
    snapshot_loaded_modules,
    zygote_rpc,
)

_MAX_EXIT_HISTORY = 1024
_PR_SET_PDEATHSIG = 1


def _verify_peer_uid(conn: socket.socket) -> None:
    """Enforce owner-only OS-UID boundary via SO_PEERCRED on Linux."""
    if sys.platform != "linux":
        return
    so_peercred = getattr(socket, "SO_PEERCRED", 17)
    raw = conn.getsockopt(socket.SOL_SOCKET, so_peercred, struct.calcsize("3i"))
    _pid, uid, _gid = struct.unpack("3i", raw)
    if uid != os.getuid():
        raise PermissionError(f"Rejected Zygote peer uid={uid} (expected {os.getuid()})")


def _set_pdeathsig_linux(sig: int = signal.SIGTERM) -> bool:
    if sys.platform != "linux":
        return False
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        rc = libc.prctl(_PR_SET_PDEATHSIG, int(sig), 0, 0, 0)
        return rc == 0
    except OSError:
        return False


_MAX_THREAD_NAME_ENTRIES = 16
_PRELOAD_THREAD_ENV_DEFAULTS: tuple[tuple[str, str], ...] = (
    ("OMP_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("TOKENIZERS_PARALLELISM", "false"),
)


def _hash_preloaded_parent_files(
    preloaded_files: Sequence[str],
    parent_root: Path | None,
) -> dict[str, str] | None:
    if parent_root is None:
        return None
    try:
        resolved_root = parent_root.resolve()
    except (OSError, RuntimeError):
        return None
    hashes: dict[str, str] = {}
    for raw_file in preloaded_files:
        raw_path = Path(raw_file)
        try:
            resolved_file = raw_path.resolve()
        except (OSError, RuntimeError):
            return None
        lexical_under = raw_path.is_relative_to(parent_root) or raw_path.is_relative_to(
            resolved_root
        )
        if not resolved_file.is_relative_to(resolved_root):
            if lexical_under:
                return None
            continue
        if not resolved_file.is_file():
            return None
        rel = resolved_file.relative_to(resolved_root).as_posix()
        try:
            hashes[rel] = hashlib.sha256(resolved_file.read_bytes()).hexdigest()
        except OSError:
            return None
    return hashes


def _thread_count() -> int:
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("Threads:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return -1


def _os_thread_names(limit: int = _MAX_THREAD_NAME_ENTRIES) -> list[str]:
    if sys.platform != "linux":
        return []
    task_dir = Path("/proc/self/task")
    names: list[str] = []
    try:
        entries = sorted(task_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return []
    for entry in entries:
        try:
            comm = (entry / "comm").read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if comm:
            names.append(comm)
        if len(names) >= limit:
            break
    return names


def _python_thread_snapshot(limit: int = _MAX_THREAD_NAME_ENTRIES) -> tuple[int, list[str]]:
    threads = threading.enumerate()
    return len(threads), [thread.name for thread in threads[:limit]]


def _read_start_ticks(pid: int) -> int | None:
    if sys.platform != "linux" or pid <= 0:
        return None
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        fields = stat_text.rsplit(")", 1)[1].split()
        return int(fields[19])
    except (FileNotFoundError, ProcessLookupError, IndexError, ValueError, OSError):
        return None


def _release_omp_threads() -> None:
    with contextlib.suppress(Exception):
        sys_utils = sys.modules.get("vllm.utils.system_utils")
        if sys_utils is not None:
            release = getattr(sys_utils, "_release_libgomp_threads", None)
            if callable(release):
                release()


def _install_npu_safe_maybe_force_spawn() -> None:
    sys_utils = sys.modules.get("vllm.utils.system_utils")
    if sys_utils is None:
        return
    orig = getattr(sys_utils, "_maybe_force_spawn", None)
    if orig is None or getattr(orig, "_inferrsi_zygote_wrapped", False):
        return

    def wrapped() -> None:
        orig()
        if os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") != "spawn":
            if is_npu_initialized():
                os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    wrapped._inferrsi_zygote_wrapped = True  # type: ignore[attr-defined]
    sys_utils._maybe_force_spawn = wrapped


def _decode_wait_status(status: int) -> int:
    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status)
    if os.WIFSIGNALED(status):
        return -os.WTERMSIG(status)
    return -1


def _write_atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def _signal_pgid_best_effort(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass
    except PermissionError:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pgid, sig)


def _terminate_pgid_best_effort(
    pgid: int,
    grace_s: float = 2.0,
    *,
    reap_hook: Callable[[], None] | None = None,
) -> bool:
    if pgid <= 0 or pgid == os.getpgrp():
        return True
    _signal_pgid_best_effort(pgid, signal.SIGTERM)
    deadline = time.monotonic() + max(0.1, grace_s)
    while time.monotonic() < deadline:
        if reap_hook is not None:
            with contextlib.suppress(Exception):
                reap_hook()
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            pass
        time.sleep(0.05)

    _signal_pgid_best_effort(pgid, signal.SIGKILL)
    kill_deadline = time.monotonic() + max(0.1, min(1.0, grace_s))
    while time.monotonic() < kill_deadline:
        if reap_hook is not None:
            with contextlib.suppress(Exception):
                reap_hook()
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            pass
        time.sleep(0.05)
    try:
        os.killpg(pgid, 0)
        return False
    except ProcessLookupError:
        return True
    except PermissionError:
        return False


class AscendZygoteServer:
    """Resident owner-only fork server with layered pre-import and generation fencing."""

    def __init__(
        self,
        socket_path: Path,
        *,
        generation: str,
        policy: ZygotePreloadPolicy | None = None,
        parent_root: Path | None = None,
        parent_fd: int | None = None,
        bind_pdeathsig: bool = False,
        ready_file: Path | None = None,
        probed_npu: Mapping[str, Any] | None = None,
        max_spawn_history: int = _MAX_EXIT_HISTORY,
        idle_timeout_seconds: float | None = None,
        recovery_lock_path: Path | None = None,
    ) -> None:
        self.socket_path = Path(socket_path).resolve()
        self.generation = generation
        self.policy = policy or ZygotePreloadPolicy()
        self.policy.validate()
        self.parent_root = (
            Path(parent_root).resolve() if parent_root is not None else None
        )
        self.parent_fd = parent_fd
        self.bind_pdeathsig = bind_pdeathsig
        self.ready_file = Path(ready_file).resolve() if ready_file is not None else None
        self.probed_npu = dict(probed_npu) if probed_npu is not None else None
        self.max_spawn_history = max(1, int(max_spawn_history))
        self.idle_timeout_seconds = (
            float(idle_timeout_seconds) if idle_timeout_seconds is not None else None
        )
        self.recovery_lock_path = (
            Path(recovery_lock_path).resolve() if recovery_lock_path is not None else None
        )

        self._start_env: dict[str, str] = dict(os.environ)
        self._import_mutated_keys: set[str] = set()
        self._preload_default_env_keys: set[str] = set()
        self._guard_handle: ForksafeGuardHandle | None = None
        self._preload_summary: dict[str, Any] = {}
        self._preloaded_files: tuple[str, ...] = ()
        self._preloaded_modules: tuple[str, ...] = ()
        self._fenced = False
        self._live_children: dict[int, Path | None] = {}
        self._exit_codes: OrderedDict[int, int] = OrderedDict()
        self._spawn_outcomes: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._spawn_history_evicted = False
        self._unsequenced_evicted = False
        self._max_evicted_spawn_seq = 0

    def preload(self) -> dict[str, Any]:
        """Execute layered pre-import while asserting NPU stays uninitialized."""
        preload_defaults = dict(_PRELOAD_THREAD_ENV_DEFAULTS)
        self._preload_default_env_keys = set()
        for key, value in _PRELOAD_THREAD_ENV_DEFAULTS:
            if key not in os.environ:
                os.environ[key] = value
                self._preload_default_env_keys.add(key)

        t0 = time.perf_counter()
        guard_summary: dict[str, Any] = {"installed": False, "reason": "disabled"}
        probe_s = 0.0

        if self.policy.enable_forksafe_npu:
            os.environ["PYTORCH_HAL_BASED_NPU_CHECK"] = "1"
            t_probe = time.perf_counter()
            self._guard_handle = install_forksafe_npu_guards(probed=self.probed_npu)
            probe_s = time.perf_counter() - t_probe
            guard_summary = self._guard_handle.summary()

        timings: list[dict[str, Any]] = []
        for mod_name in self.policy.base_modules:
            mt0 = time.perf_counter()
            importlib.import_module(mod_name)
            dt = time.perf_counter() - mt0
            assert_npu_uninitialized(f"after importing {mod_name!r}")
            timings.append({"module": mod_name, "s": round(dt, 4)})

        _install_npu_safe_maybe_force_spawn()

        for key, value in os.environ.items():
            if (
                key in self._preload_default_env_keys
                and value == preload_defaults.get(key)
            ):
                continue
            if self._start_env.get(key) != value:
                self._import_mutated_keys.add(key)

        _release_omp_threads()
        gc.collect()
        if hasattr(gc, "freeze"):
            if _thread_count() == 1 and all(
                not callable(handler) or handler is signal.default_int_handler
                for handler in map(signal.getsignal, signal.valid_signals())
            ):
                freeze_owned_heap()
            else:
                gc.freeze()

        self._preloaded_files, self._preloaded_modules = snapshot_loaded_modules()
        assert_npu_uninitialized("after zygote preload")
        excluded_prefix_leaks = sorted(
            mod_name for mod_name in self._preloaded_modules if self.policy.is_excluded(mod_name)
        )
        preloaded_parent_hashes = _hash_preloaded_parent_files(
            self._preloaded_files, self.parent_root
        )

        self._preload_summary = {
            "preload_s": round(time.perf_counter() - t0, 4),
            "probe_s": round(probe_s, 4),
            "guard": guard_summary,
            "npu_initialized": is_npu_initialized(),
            "threads": _thread_count(),
            "python_threads": threading.active_count(),
            "os_thread_names": _os_thread_names(),
            "modules_loaded": len(self._preloaded_modules),
            "preloaded_files_count": len(self._preloaded_files),
            "import_mutated_env": sorted(self._import_mutated_keys),
            "excluded_prefixes": list(self.policy.excluded_prefixes),
            "excluded_prefix_leaks": excluded_prefix_leaks,
            "excluded_prefix_leak_count": len(excluded_prefix_leaks),
            "parent_root": str(self.parent_root) if self.parent_root is not None else None,
            "preloaded_parent_hashes": preloaded_parent_hashes,
            "timings": timings,
        }
        return dict(self._preload_summary)

    def _reap_children(self) -> None:
        while True:
            try:
                pid, status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            except OSError as exc:
                if exc.errno == errno.ECHILD:
                    break
                raise
            if pid == 0:
                break
            code = _decode_wait_status(status)
            exit_path = self._live_children.pop(pid, None)
            self._exit_codes[pid] = code
            while len(self._exit_codes) > _MAX_EXIT_HISTORY:
                self._exit_codes.popitem(last=False)
            if exit_path is not None:
                with contextlib.suppress(OSError):
                    _write_atomic_json(exit_path, {"pid": pid, "returncode": code})

    def _terminate_all_children(self, grace_s: float = 2.0) -> None:
        for pid in list(self._live_children):
            with contextlib.suppress(Exception):
                _terminate_pgid_best_effort(pid, grace_s=grace_s, reap_hook=self._reap_children)
        with contextlib.suppress(Exception):
            self._reap_children()

    def _run_child(
        self,
        req: Mapping[str, Any],
        *,
        ready_w: int,
        close_fds: Sequence[int],
    ) -> None:
        code = 1
        try:
            for fd in close_fds:
                with contextlib.suppress(OSError):
                    os.close(fd)

            signal.signal(signal.SIGCHLD, signal.SIG_DFL)
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            signal.signal(signal.SIGINT, signal.default_int_handler)

            # Establish an isolated process group/session BEFORE signaling parent.
            os.setsid()
            try:
                os.write(ready_w, b"1")
            finally:
                with contextlib.suppress(OSError):
                    os.close(ready_w)

            stdout_path = req.get("stdout_path")
            stderr_path = req.get("stderr_path")
            if stdout_path:
                Path(stdout_path).parent.mkdir(parents=True, exist_ok=True)
                out_fd = os.open(stdout_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                os.dup2(out_fd, 1)
                if not stderr_path or stderr_path == stdout_path:
                    os.dup2(out_fd, 2)
                os.close(out_fd)
            if stderr_path and stderr_path != stdout_path:
                Path(stderr_path).parent.mkdir(parents=True, exist_ok=True)
                err_fd = os.open(stderr_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                os.dup2(err_fd, 2)
                os.close(err_fd)

            null_fd = os.open(os.devnull, os.O_RDONLY)
            os.dup2(null_fd, 0)
            os.close(null_fd)

            cwd = req.get("cwd")
            if cwd:
                os.chdir(cwd)

            # Clear preload-only thread clamp defaults unless mutated during import,
            # so forked children see the same default env as cold-launched processes.
            for key in self._preload_default_env_keys:
                if key not in self._import_mutated_keys:
                    os.environ.pop(key, None)

            # Apply per-launch environment overrides without clobbering import-time
            # mutations (such as ASCEND_CUSTOM_OPP_PATH) with pre-import defaults.
            for key, value in (req.get("env") or {}).items():
                if key in self._import_mutated_keys and value == self._start_env.get(key):
                    continue
                if value is None:
                    if key not in self._import_mutated_keys:
                        os.environ.pop(key, None)
                else:
                    os.environ[key] = str(value)

            os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "fork")
            if self.policy.enable_forksafe_npu:
                os.environ["PYTORCH_HAL_BASED_NPU_CHECK"] = "1"
                if (
                    self._guard_handle is not None
                    and not bool(req.get("keep_forksafe_guards_in_child", False))
                ):
                    # Restore native torch.npu callables in the forked child's CoW copy
                    # while keeping the parent Zygote's forksafe guards intact.
                    self._guard_handle.uninstall()

            def _module_package_path(mod_obj: Any) -> Any:
                try:
                    mod_dict = object.__getattribute__(mod_obj, "__dict__")
                except AttributeError:
                    return None
                if not isinstance(mod_dict, dict) or "__path__" not in mod_dict:
                    return None
                pkg_path = mod_dict["__path__"]
                if pkg_path is None or isinstance(pkg_path, (str, bytes)):
                    return None
                try:
                    iter(pkg_path)
                except TypeError:
                    return None
                return pkg_path

            remove_paths: set[str] = set()
            for raw_rm in req.get("remove_sys_path") or ():
                if raw_rm:
                    text = str(raw_rm)
                    remove_paths.add(text)
                    with contextlib.suppress(OSError, RuntimeError):
                        remove_paths.add(str(Path(text).resolve()))
            if remove_paths:
                remove_path_objs = tuple(Path(rm) for rm in remove_paths)
                kept_sys_path: list[str] = []
                for entry in sys.path:
                    resolved_entry = entry
                    with contextlib.suppress(OSError, RuntimeError):
                        if entry:
                            resolved_entry = str(Path(entry).resolve())
                    entry_path = Path(resolved_entry) if resolved_entry else None
                    if (
                        entry in remove_paths
                        or resolved_entry in remove_paths
                        or (
                            entry_path is not None
                            and any(entry_path.is_relative_to(rm) for rm in remove_path_objs)
                        )
                    ):
                        continue
                    kept_sys_path.append(entry)
                sys.path[:] = kept_sys_path
                for mod_obj in list(sys.modules.values()):
                    pkg_path = _module_package_path(mod_obj)
                    if pkg_path is None:
                        continue
                    filtered: list[object] = []
                    for entry in pkg_path:
                        if not isinstance(entry, (str, os.PathLike)):
                            filtered.append(entry)
                            continue
                        entry_str = os.fspath(entry)
                        if not isinstance(entry_str, str):
                            filtered.append(entry)
                            continue
                        entry_path = Path(entry_str)
                        if any(
                            entry_str == rm
                            or entry_path == Path(rm)
                            or entry_path.is_relative_to(Path(rm))
                            for rm in remove_paths
                        ):
                            continue
                        filtered.append(entry)
                    if isinstance(pkg_path, list):
                        pkg_path[:] = filtered
                    else:
                        mod_obj.__path__ = filtered
                importlib.invalidate_caches()

            prepend_paths = [str(p) for p in (req.get("prepend_sys_path") or ()) if p]
            if prepend_paths:
                for path_entry in reversed(prepend_paths):
                    if path_entry in sys.path:
                        sys.path.remove(path_entry)
                    sys.path.insert(0, path_entry)
                # Update __path__ on already-loaded packages (CoW child only) so
                # unloaded hot-zone submodules resolve from candidate overlays
                # rather than the parent checkout's package __path__.
                for mod_name, mod_obj in list(sys.modules.items()):
                    pkg_path = _module_package_path(mod_obj)
                    if pkg_path is None:
                        continue
                    rel_parts = mod_name.split(".")
                    for path_entry in reversed(prepend_paths):
                        candidate_pkg_dir = Path(path_entry).joinpath(*rel_parts)
                        if candidate_pkg_dir.is_dir():
                            dir_str = str(candidate_pkg_dir)
                            if isinstance(pkg_path, list):
                                if dir_str in pkg_path:
                                    pkg_path.remove(dir_str)
                                pkg_path.insert(0, dir_str)
                            else:
                                existing = [p for p in pkg_path if p != dir_str]
                                mod_obj.__path__ = [dir_str, *existing]
                importlib.invalidate_caches()

            entrypoint = req.get("entrypoint", "vllm_serve")
            argv = list(req["argv"])
            if entrypoint == "vllm_serve":
                sys.argv = argv
                cli_main = importlib.import_module("vllm.entrypoints.cli.main")
                cli_main.main()
            elif entrypoint == "python_module":
                module_name = str(req["module"])
                sys.argv = [module_name, *argv]
                runpy.run_module(module_name, run_name="__main__", alter_sys=True)
            else:
                raise ValueError(f"Unsupported Zygote child entrypoint: {entrypoint!r}")
            code = 0
        except SystemExit as exc:
            if exc.code is None:
                code = 0
            elif isinstance(exc.code, int):
                code = exc.code
            else:
                print(exc.code, file=sys.stderr, flush=True)
                code = 1
        except BaseException:
            traceback.print_exc()
        finally:
            with contextlib.suppress(Exception):
                sys.stdout.flush()
                sys.stderr.flush()
            os._exit(code)

    def serve_forever(self) -> None:
        """Preload modules, bind owner-only AF_UNIX socket, and serve spawn RPCs."""
        if fcntl is None or not hasattr(os, "fork") or not hasattr(os, "setsid"):
            raise OSError("AscendZygoteServer requires a POSIX host with fork/setsid/fcntl")
        if self.bind_pdeathsig:
            _set_pdeathsig_linux(signal.SIGTERM)

        info = self.preload()

        sock_dir = self.socket_path.parent
        sock_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(sock_dir, 0o700)
        if self.socket_path.exists():
            self.socket_path.unlink()

        # Self-pipe for immediate SIGCHLD reaping without zombies.
        sig_r, sig_w = os.pipe()
        for fd in (sig_r, sig_w):
            flags = fcntl.fcntl(fd, fcntl.F_GETFL)
            fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)

        stop_requested = False

        def _on_sigchld(_signum: int, _frame: Any) -> None:
            with contextlib.suppress(OSError):
                os.write(sig_w, b"c")

        def _on_term(_signum: int, _frame: Any) -> None:
            nonlocal stop_requested
            stop_requested = True
            with contextlib.suppress(OSError):
                os.write(sig_w, b"t")

        signal.signal(signal.SIGCHLD, _on_sigchld)
        signal.signal(signal.SIGTERM, _on_term)
        signal.signal(signal.SIGINT, _on_term)

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(os.fspath(self.socket_path))
        os.chmod(self.socket_path, 0o600)
        srv.listen(16)
        srv.setblocking(False)

        if self.ready_file is not None:
            self.ready_file.parent.mkdir(parents=True, exist_ok=True)
            _write_atomic_json(
                self.ready_file,
                {
                    "pid": os.getpid(),
                    "pgid": os.getpgrp(),
                    "generation": self.generation,
                    "socket_path": str(self.socket_path),
                    "preloaded_files": list(self._preloaded_files),
                    "preloaded_modules": list(self._preloaded_modules),
                    "preload": info,
                },
            )

        last_activity = time.monotonic()
        try:
            while not stop_requested:
                watch_fds: list[Any] = [srv, sig_r]
                if self.parent_fd is not None:
                    watch_fds.append(self.parent_fd)
                try:
                    readable, _, _ = select.select(watch_fds, [], [], 0.25)
                except InterruptedError:
                    self._reap_children()
                    continue

                if sig_r in readable:
                    with contextlib.suppress(OSError):
                        os.read(sig_r, 4096)
                    self._reap_children()

                if self.parent_fd is not None and self.parent_fd in readable:
                    # Parent liveness pipe closed (owner died / SIGKILLed): fence and tear down.
                    try:
                        chunk = os.read(self.parent_fd, 64)
                    except OSError:
                        chunk = b""
                    if not chunk:
                        self._fenced = True
                        self._terminate_all_children(grace_s=2.0)
                        break

                if srv in readable:
                    try:
                        conn, _ = srv.accept()
                    except BlockingIOError:
                        continue
                    conn.settimeout(15.0)
                    last_activity = time.monotonic()
                    should_stop = self._handle_connection(conn, srv, sig_r, sig_w)
                    if should_stop:
                        break

                self._reap_children()
                if self._live_children:
                    last_activity = time.monotonic()
                elif (
                    self.idle_timeout_seconds is not None
                    and (time.monotonic() - last_activity) >= self.idle_timeout_seconds
                ):
                    if self._try_idle_exit_locked(srv):
                        break
                    last_activity = time.monotonic()
        finally:
            self._fenced = True
            with contextlib.suppress(Exception):
                self._terminate_all_children(grace_s=2.0)
            with contextlib.suppress(OSError):
                srv.close()
            for fd in (sig_r, sig_w):
                with contextlib.suppress(OSError):
                    os.close(fd)
            if self.parent_fd is not None:
                with contextlib.suppress(OSError):
                    os.close(self.parent_fd)
            with contextlib.suppress(OSError):
                self.socket_path.unlink()

    def _try_idle_exit_locked(self, srv: socket.socket) -> bool:
        """Atomically verify no live children or queued clients under recovery.lock before exit.

        Acquires ``recovery_lock_path`` (shared with ``ZygoteCampaign.attach_or_start``)
        and re-checks both ``_live_children`` and queued socket connections before
        closing and unlinking ``socket_path``, eliminating attach-vs-idle-exit TOCTOU.
        """
        lock_fd: int | None = None
        try:
            if self.recovery_lock_path is not None and fcntl is not None:
                self.recovery_lock_path.parent.mkdir(parents=True, exist_ok=True)
                lock_fd = os.open(self.recovery_lock_path, os.O_CREAT | os.O_RDWR, 0o600)
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
            self._reap_children()
            if self._live_children:
                return False
            pending, _, _ = select.select([srv], [], [], 0.0)
            if pending:
                return False
            self._fenced = True
            with contextlib.suppress(OSError):
                srv.close()
            with contextlib.suppress(OSError):
                self.socket_path.unlink()
            return True
        finally:
            if lock_fd is not None:
                with contextlib.suppress(OSError):
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                with contextlib.suppress(OSError):
                    os.close(lock_fd)

    def _handle_connection(
        self,
        conn: socket.socket,
        srv: socket.socket,
        sig_r: int,
        sig_w: int,
    ) -> bool:
        try:
            _verify_peer_uid(conn)
            req = recv_frame(conn)
            cmd = req.get("cmd")

            if cmd == "ping":
                self._reap_children()
                send_frame(
                    conn,
                    {
                        "ok": True,
                        "pid": os.getpid(),
                        "pgid": os.getpgrp(),
                        "generation": self.generation,
                        "fenced": self._fenced,
                        "npu_initialized": is_npu_initialized(),
                        "threads": _thread_count(),
                        "python_threads": threading.active_count(),
                        "os_thread_names": _os_thread_names(),
                        "guard_counts": (
                            dict(self._guard_handle.counts)
                            if self._guard_handle is not None
                            else {}
                        ),
                        "live_children": sorted(self._live_children),
                        "preloaded_files": list(self._preloaded_files),
                        "preloaded_modules": list(self._preloaded_modules),
                        "preload": self._preload_summary,
                    },
                )
                return False

            if cmd == "fence":
                self._fenced = True
                send_frame(
                    conn,
                    {
                        "ok": True,
                        "fenced": True,
                        "generation": self.generation,
                        "live_children": sorted(self._live_children),
                    },
                )
                return False

            if cmd == "spawn_status":
                self._reap_children()
                request_id = req.get("request_id")
                if not isinstance(request_id, str) or not request_id:
                    send_frame(conn, {"ok": False, "error": "invalid_request_id"})
                    return False
                outcome = self._spawn_outcomes.get(request_id)
                if outcome is None:
                    req_seq = req.get("spawn_seq")
                    valid_seq = isinstance(req_seq, int) and not isinstance(req_seq, bool)
                    evicted_possible = self._spawn_history_evicted and (
                        self._unsequenced_evicted
                        or not valid_seq
                        or req_seq <= self._max_evicted_spawn_seq
                    )
                    send_frame(
                        conn,
                        {
                            "ok": True,
                            "found": False,
                            "evicted": evicted_possible,
                            "status": "evicted_unknown" if evicted_possible else "not_found",
                            "request_id": request_id,
                        },
                    )
                else:
                    child_pid = int(outcome["pid"])
                    send_frame(
                        conn,
                        {
                            "ok": True,
                            "found": True,
                            "evicted": False,
                            "status": "found",
                            "request_id": request_id,
                            "exited": child_pid in self._exit_codes,
                            **outcome,
                        },
                    )
                return False

            if cmd == "child_status":
                self._reap_children()
                pid = req.get("pid")
                if not isinstance(pid, int) or pid <= 0:
                    send_frame(conn, {"ok": False, "error": "invalid_pid"})
                    return False
                if pid in self._exit_codes:
                    send_frame(
                        conn,
                        {
                            "ok": True,
                            "pid": pid,
                            "exited": True,
                            "returncode": self._exit_codes[pid],
                        },
                    )
                else:
                    send_frame(
                        conn,
                        {
                            "ok": True,
                            "pid": pid,
                            "exited": False,
                            "returncode": None,
                        },
                    )
                return False

            if cmd == "terminate_children":
                self._fenced = True
                self._terminate_all_children(grace_s=float(req.get("grace_s", 2.0)))
                send_frame(
                    conn,
                    {
                        "ok": True,
                        "live_children": sorted(self._live_children),
                    },
                )
                return False

            if cmd == "shutdown":
                self._fenced = True
                if req.get("terminate_children", True):
                    self._terminate_all_children(grace_s=float(req.get("grace_s", 2.0)))
                send_frame(conn, {"ok": True, "fenced": True})
                return True

            if cmd == "spawn":
                if self._fenced:
                    send_frame(
                        conn,
                        {"ok": False, "fenced": True, "error": "zygote_fenced"},
                    )
                    return False
                expected_gen = req.get("expected_generation")
                if expected_gen is not None and expected_gen != self.generation:
                    send_frame(
                        conn,
                        {
                            "ok": False,
                            "error": "generation_mismatch",
                            "generation": self.generation,
                        },
                    )
                    return False

                assert_npu_uninitialized("before fork in AscendZygoteServer")
                _release_omp_threads()
                py_threads, py_thread_names = _python_thread_snapshot()
                os_threads_before_fork = _thread_count()
                if py_threads > 1:
                    send_frame(
                        conn,
                        {
                            "ok": False,
                            "error": "python_threads_active_before_fork",
                            "python_threads": py_threads,
                            "python_thread_names": py_thread_names,
                            "threads": os_threads_before_fork,
                        },
                    )
                    return False

                ready_r, ready_w = os.pipe()
                t_fork0 = time.perf_counter()
                pid = os.fork()
                if pid == 0:
                    close_list = [ready_r, srv.fileno(), conn.fileno(), sig_r, sig_w]
                    if self.parent_fd is not None:
                        close_list.append(self.parent_fd)
                    self._run_child(req, ready_w=ready_w, close_fds=close_list)

                os.close(ready_w)
                try:
                    ack = os.read(ready_r, 1)
                finally:
                    os.close(ready_r)
                fork_ms = (time.perf_counter() - t_fork0) * 1000.0
                if ack != b"1":
                    self._reap_children()
                    send_frame(
                        conn,
                        {"ok": False, "error": "child_failed_before_setsid"},
                    )
                    return False

                exit_path_raw = req.get("exit_status_path")
                exit_path = Path(exit_path_raw) if exit_path_raw else None
                self._live_children[pid] = exit_path
                raw_seq = req.get("spawn_seq")
                spawn_seq = (
                    raw_seq
                    if isinstance(raw_seq, int) and not isinstance(raw_seq, bool) and raw_seq > 0
                    else None
                )
                outcome = {
                    "pid": pid,
                    "pgid": pid,
                    "start_ticks": _read_start_ticks(pid),
                    "spawn_seq": spawn_seq,
                    "generation": self.generation,
                    "fork_ms": round(fork_ms, 2),
                    "threads_before_fork": os_threads_before_fork,
                    "python_threads_before_fork": py_threads,
                }
                request_id = req.get("request_id")
                if isinstance(request_id, str) and request_id:
                    self._spawn_outcomes[request_id] = outcome
                    while len(self._spawn_outcomes) > self.max_spawn_history:
                        _evicted_id, evicted_outcome = self._spawn_outcomes.popitem(last=False)
                        self._spawn_history_evicted = True
                        evicted_seq = evicted_outcome.get("spawn_seq")
                        if isinstance(evicted_seq, int):
                            if evicted_seq > self._max_evicted_spawn_seq:
                                self._max_evicted_spawn_seq = evicted_seq
                        else:
                            self._unsequenced_evicted = True
                send_frame(conn, {"ok": True, **outcome})
                return False

            send_frame(conn, {"ok": False, "error": f"unknown_cmd:{cmd!r}"})
            return False
        except Exception as exc:
            with contextlib.suppress(Exception):
                send_frame(conn, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            return False
        finally:
            with contextlib.suppress(Exception):
                conn.close()


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="InferRSI opt-in Ascend Zygote server")
    sub = parser.add_subparsers(dest="cmd", required=True)

    serve_p = sub.add_parser("serve")
    serve_p.add_argument("--config", required=True, help="JSON bootstrap file for Zygote server")

    ping_p = sub.add_parser("ping")
    ping_p.add_argument("--sock", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "serve":
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        policy = ZygotePreloadPolicy(
            base_modules=tuple(cfg.get("base_modules", DEFAULT_FROZEN_BASE_MODULES)),
            excluded_prefixes=tuple(cfg.get("excluded_prefixes", DEFAULT_HOT_ZONE_PREFIXES)),
            enable_forksafe_npu=bool(cfg.get("enable_forksafe_npu", True)),
        )
        parent_root_raw = cfg.get("parent_root")
        ready_file_raw = cfg.get("ready_file")
        lock_path_raw = cfg.get("recovery_lock_path")
        server = AscendZygoteServer(
            Path(cfg["socket_path"]),
            generation=str(cfg["generation"]),
            policy=policy,
            parent_root=Path(parent_root_raw) if parent_root_raw else None,
            parent_fd=cfg.get("parent_fd"),
            bind_pdeathsig=bool(cfg.get("bind_pdeathsig", False)),
            ready_file=Path(ready_file_raw) if ready_file_raw else None,
            probed_npu=cfg.get("probed_npu"),
            max_spawn_history=int(cfg.get("max_spawn_history", _MAX_EXIT_HISTORY)),
            idle_timeout_seconds=cfg.get("idle_timeout_seconds"),
            recovery_lock_path=Path(lock_path_raw) if lock_path_raw else None,
        )
        server.serve_forever()
        return 0

    if args.cmd == "ping":
        print(json.dumps(zygote_rpc(args.sock, {"cmd": "ping"}), indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(_main())
