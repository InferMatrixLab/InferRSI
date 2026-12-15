"""Filesystem confinement for candidate build and trial commands.

``execute_command`` is unchanged. The namespace backend builds a fresh root
from the writable set, the readable set and the Python runtime. It does not
remount the host root, and it does not pass the coordinator environment
through. If that view cannot be built, execution is refused. ``FixtureBackend``
is a test double: it enforces the same view with an import hook and a minimal
environment, which is not mount-namespace confinement.

Callers may add device nodes (bound read-write, e.g. one GPU's ``/dev/nvidiaN``),
extra read-only runtime paths (e.g. the driver's user-space libraries) and extra
environment variables. Every command runs as PID 1 of its own PID namespace, so
when it exits or is killed nothing it started survives. With device nodes, the
jail also gets a fresh ``/proc``; the host ``/proc`` is never bound. Every jail
has an empty ``/tmp`` and ``/dev/shm``, plus ``/dev/null``, ``/dev/zero`` and
``/dev/urandom``.
"""

import json
import os
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_ENV_ALLOW = frozenset({"PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "PYTHONIOENCODING"})
_PACKAGE_ROOT = str(Path(__file__).resolve().parents[3])
_SUPERVISOR = (
    "import sys; sys.path.insert(0, sys.argv[1]); "
    "from inferrsi.harness.executor.confinement import enter_namespace; "
    "enter_namespace(sys.argv[2])"
)
_REAP_SECONDS = 10.0
_GUARD = """
import builtins
import os

_roots = [item for item in os.environ.get("INFERRSI_VISIBLE_ROOTS", "").split(os.pathsep) if item]
_builtin_open = builtins.open
_os_open = os.open


def _allowed(file):
    if not isinstance(file, (str, bytes, os.PathLike)):
        return True
    text = os.fsdecode(file)
    if text.startswith("<"):
        return True
    try:
        resolved = os.path.realpath(text)
    except OSError:
        return False
    return any(resolved == root or resolved.startswith(root + os.sep) for root in _roots)


def _open(file, *args, **kwargs):
    if not _allowed(file):
        raise PermissionError(file)
    return _builtin_open(file, *args, **kwargs)


def _open_fd(path, flags, mode=0o777, *, dir_fd=None):
    if dir_fd is None and not _allowed(path):
        raise PermissionError(path)
    return _os_open(path, flags, mode, dir_fd=dir_fd)


builtins.open = _open
os.open = _open_fd
"""


class ConfinementUnavailable(RuntimeError):
    """The command was not executed because confinement could not be enforced."""


class UnreapedCommand(ConfinementUnavailable):
    """A killed command may still hold its devices; they must not be handed out again."""


def namespaces_available() -> bool:
    """True only when a user namespace can actually be created.

    A positive ``max_user_namespaces`` is not enough: unprivileged ``unshare``
    can still return EPERM. Callers that skip live tests must see that as
    unavailable instead of starting a command that errors.
    """
    try:
        limit = int(Path("/proc/sys/user/max_user_namespaces").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if limit <= 0:
        return False
    try:
        probe = subprocess.run(
            ["unshare", "--user", "--map-root-user", "--mount", "--", "true"],
            capture_output=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0


def minimal_environment(extra: dict | None = None) -> dict:
    """Coordinator credentials stay out. Only a fixed allowlist is copied."""
    environment = {key: os.environ[key] for key in _ENV_ALLOW if key in os.environ}
    if extra:
        environment.update(extra)
    return environment


# Broad host trees must never become jail roots; use versioned stdlib instead.
_BROAD_RUNTIME_ROOTS = frozenset({Path("/"), Path("/usr")})
_FORBIDDEN_SYMLINK_TARGETS = frozenset({Path("/"), Path("/usr"), Path("/etc"), Path("/dev")})
_POSIX_PSEUDO_DEVICES = ("/dev/null", "/dev/zero", "/dev/urandom")


def runtime_roots() -> tuple[Path, ...]:
    """Python prefixes and stdlib needed to start the interpreter. Never the host root.

    A virtualenv's ``sys.prefix`` does not contain ``encodings``; the versioned
    stdlib tree under the base install must be mounted too. Prefer that tree
    over mounting a broad ``sys.prefix`` / ``sys.base_prefix`` such as ``/usr``.
    Every candidate is filtered the same way, including system interpreters.
    """
    import sysconfig

    candidates = [Path(sys.prefix).resolve(), Path(sys.executable).resolve().parent]
    stdlib = Path(sysconfig.get_path("stdlib")).resolve()
    if stdlib.is_dir():
        candidates.append(stdlib)
    base = Path(sys.base_prefix).resolve()
    prefix = Path(sys.prefix).resolve()
    # Contained base installs (pyenv, standalone builds) may keep more than
    # stdlib under base_prefix; the loop below still drops / and /usr.
    if base != prefix and base.is_dir():
        candidates.append(base)
    roots: list[Path] = []
    for candidate in candidates:
        if candidate in _BROAD_RUNTIME_ROOTS or any(
            candidate == earlier or earlier in candidate.parents for earlier in roots
        ):
            continue
        roots.append(candidate)
    return tuple(roots)


def _elf_interpreter(executable: Path) -> str | None:
    """PT_INTERP path recorded in the executable, or None for a static binary."""
    data = executable.read_bytes()
    if data[:4] != b"\x7fELF":
        return None
    endian = "<" if data[5] == 1 else ">"
    if data[4] == 2:
        phoff = struct.unpack_from(endian + "Q", data, 32)[0]
        phentsize, phnum = struct.unpack_from(endian + "HH", data, 54)
        header = endian + "IIQQQQ"
    elif data[4] == 1:
        phoff = struct.unpack_from(endian + "I", data, 28)[0]
        phentsize, phnum = struct.unpack_from(endian + "HH", data, 42)
        header = endian + "IIIIIIII"
    else:
        raise ConfinementUnavailable("unsupported ELF class")
    for index in range(phnum):
        start = phoff + index * phentsize
        fields = struct.unpack_from(header, data, start)
        if fields[0] != 3:
            continue
        offset, size = (fields[2], fields[5]) if data[4] == 2 else (fields[1], fields[4])
        return data[offset : offset + size].split(b"\0", 1)[0].decode()
    return None


def _shared_libraries(executable: Path) -> tuple[str, ...]:
    """Absolute libraries ldd resolves. The virtual dynamic linker object is skipped."""
    try:
        completed = subprocess.run(
            ["ldd", os.fspath(executable)], capture_output=True, text=True, check=False
        )
    except OSError as exc:
        raise ConfinementUnavailable(f"ldd unavailable: {exc}") from exc
    if completed.returncode != 0:
        raise ConfinementUnavailable(completed.stderr.strip() or "ldd failed")
    found: list[str] = []
    for line in completed.stdout.splitlines():
        part = line.split("=>", 1)[1] if "=>" in line else line
        tokens = part.split()
        if tokens and tokens[0].startswith("/"):
            found.append(tokens[0])
    return tuple(found)


def runtime_files() -> tuple[Path, ...]:
    """Loader and shared libraries that live outside the Python prefix."""
    executable = Path(sys.executable)
    names: list[Path] = []
    interpreter = _elf_interpreter(executable)
    if interpreter:
        names.append(Path(interpreter))
    elif executable.read_bytes()[:4] == b"\x7fELF":
        return ()
    for item in _shared_libraries(executable):
        names.append(Path(item))
    cache = Path("/etc/ld.so.cache")
    if cache.is_file():
        names.append(cache)
    unique: list[Path] = []
    for path in names:
        if path not in unique:
            unique.append(path)
    return tuple(unique)


def _covered(path: Path, covered: list[Path]) -> bool:
    return any(path == root or root in path.parents for root in covered)


def _validate_normalized_absolute_path(path: Path | str | None, *, label: str = "mount") -> Path:
    if not isinstance(path, (str, Path)):
        raise ConfinementUnavailable(f"refusing invalid {label} path: {path!r}")
    raw = os.fspath(path)
    if (
        not raw
        or not os.path.isabs(raw)
        or raw == "/"
        or raw.startswith("//")
        or os.path.normpath(raw) != raw
    ):
        raise ConfinementUnavailable(f"refusing non-normalized {label} path: {raw!r}")
    return Path(raw)


def _is_forbidden_symlink_target(target: Path) -> bool:
    if target in _FORBIDDEN_SYMLINK_TARGETS:
        return True
    for root in _FORBIDDEN_SYMLINK_TARGETS:
        try:
            if root.exists() and target == root.resolve(strict=True):
                return True
        except OSError:
            continue
    return False


def _resolve_runtime_symlink(path: Path) -> tuple[Path, bool]:
    try:
        resolved = Path(os.path.realpath(path, strict=True))
    except (OSError, RuntimeError) as exc:
        raise ConfinementUnavailable(f"unresolvable runtime symlink {path}: {exc}") from exc
    if _is_forbidden_symlink_target(resolved):
        raise ConfinementUnavailable(
            f"refusing runtime symlink {path} resolving to forbidden root {resolved}"
        )
    try:
        st = os.lstat(resolved)
    except OSError as exc:
        raise ConfinementUnavailable(
            f"unresolvable runtime symlink target {resolved}: {exc}"
        ) from exc
    is_dir = stat.S_ISDIR(st.st_mode)
    if not (is_dir or stat.S_ISREG(st.st_mode)):
        raise ConfinementUnavailable(
            f"refusing runtime symlink {path} targeting non-file/non-directory {resolved}"
        )
    return resolved, is_dir


def _validate_device_node(path: Path, *, char_only: bool = False) -> None:
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise ConfinementUnavailable(f"device node unavailable: {path}: {exc}") from exc
    mode = st.st_mode
    if stat.S_ISLNK(mode):
        raise ConfinementUnavailable(f"refusing symlink device path: {path}")
    if char_only:
        if not stat.S_ISCHR(mode):
            raise ConfinementUnavailable(f"refusing non-character device path: {path}")
    elif not (stat.S_ISCHR(mode) or stat.S_ISBLK(mode)):
        raise ConfinementUnavailable(f"refusing non-device path: {path}")


def namespace_plan(
    writable: tuple[Path, ...],
    readable: tuple[Path, ...],
    devices: tuple[Path, ...] = (),
    runtime: tuple[Path, ...] = (),
    env: dict | None = None,
) -> dict:
    """Mount list for a fresh root. The host root itself is not an entry."""
    mounts: list[dict] = []
    symlinks: list[dict] = []
    covered: list[Path] = []

    def add(path: Path, mode: str, *, directory: bool) -> None:
        normalized = _validate_normalized_absolute_path(path, label="mount")
        source = str(normalized)
        if any(item["source"] == source for item in mounts) or _covered(normalized, covered):
            return
        mounts.append({"source": source, "mode": mode})
        if directory:
            covered.append(normalized)

    for path in writable:
        add(path, "rw", directory=True)
    for path in devices:
        normalized = _validate_normalized_absolute_path(path, label="device")
        _validate_device_node(normalized, char_only=str(normalized) in _POSIX_PSEUDO_DEVICES)
        add(normalized, "dev", directory=False)
    for path in readable:
        add(path, "ro", directory=True)
    for path in runtime:
        normalized = _validate_normalized_absolute_path(path, label="runtime")
        try:
            st = os.lstat(normalized)
        except FileNotFoundError:
            add(normalized, "ro", directory=False)
            continue
        except OSError as exc:
            raise ConfinementUnavailable(f"invalid runtime path {normalized}: {exc}") from exc
        if stat.S_ISLNK(st.st_mode):
            resolved, is_dir = _resolve_runtime_symlink(normalized)
            add(resolved, "ro", directory=is_dir)
            if (
                normalized != resolved
                and not _covered(normalized, covered)
                and not any(item["source"] == str(normalized) for item in mounts)
                and not any(item["link"] == str(normalized) for item in symlinks)
            ):
                symlinks.append({"link": str(normalized), "target": str(resolved)})
                if is_dir:
                    covered.append(normalized)
        else:
            add(normalized, "ro", directory=stat.S_ISDIR(st.st_mode))
    for root in runtime_roots():
        add(root, "ro", directory=True)
    for extra in runtime_files():
        add(extra, "ro", directory=False)
    plan: dict = {"mounts": mounts, "env": minimal_environment(env), "proc": bool(devices)}
    if symlinks:
        plan["symlinks"] = symlinks
    return plan


def _within(path: Path, roots: tuple[Path, ...]) -> bool:
    resolved = path.resolve()
    return any(resolved == root or root in resolved.parents for root in roots)


def _outside_writable(argv: tuple[str, ...], writable: tuple[Path, ...]) -> Path | None:
    for arg in argv[1:]:
        if not arg.startswith("/"):
            continue
        path = Path(arg)
        if not _within(path, writable):
            return path
    return None


def _decode_output(stream: str | bytes | bytearray | None) -> str:
    if stream is None:
        return ""
    if isinstance(stream, (bytes, bytearray)):
        return stream.decode("utf-8", errors="replace")
    return stream


def _run_local(argv: tuple[str, ...], cwd: Path, deadline: float, environment: dict) -> dict:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ConfinementUnavailable("execution deadline exhausted before start")
    try:
        completed = subprocess.run(
            argv,
            cwd=cwd,
            env=environment,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=remaining,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "status": "timeout",
            "returncode": None,
            "stdout": _decode_output(exc.stdout),
            "stderr": _decode_output(exc.stderr),
        }
    status = "completed" if completed.returncode == 0 else "failed"
    return {
        "status": status,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def supervisor_command(config_path: Path) -> list[str]:
    """Isolated interpreter: the candidate cwd and PYTHON* variables do not reach sys.path."""
    return [sys.executable, "-I", "-c", _SUPERVISOR, _PACKAGE_ROOT, str(config_path)]


def _proc_stat(pid: int) -> list[str] | None:
    """Fields of /proc/<pid>/stat after the command name: state, ppid, ..."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return None
    fields = text.rsplit(")", 1)[-1].split()
    return fields if len(fields) > 19 else None


def _children(pid: int) -> list[tuple[int, str]]:
    """Direct children of ``pid`` with their start times."""
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        fields = _proc_stat(int(entry.name))
        if fields is not None and fields[1] == str(pid):
            found.append((int(entry.name), fields[19]))
    return found


def _running(pid: int, started: str) -> bool:
    """A zombie PID 1 has already outlived every other process in its namespace."""
    fields = _proc_stat(pid)
    return fields is not None and fields[19] == started and fields[0] != "Z"


def _kill_group(process: subprocess.Popen) -> None:
    """Kill unshare, its session and the namespace's PID 1; return once all are gone.

    PID 1 is found and killed directly because it may have left the session
    with setsid. Killing PID 1 tears down the whole PID namespace.
    """
    inits = _children(process.pid)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    for pid, started in inits:
        if not _running(pid, started):
            continue
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()
    for stream in (process.stdout, process.stderr):
        if stream is not None:
            stream.close()
    give_up = time.monotonic() + _REAP_SECONDS
    while True:
        try:
            os.killpg(process.pid, 0)
            group_left = True
        except ProcessLookupError:
            group_left = False
        if not group_left and not any(_running(pid, started) for pid, started in inits):
            return
        if time.monotonic() > give_up:
            raise UnreapedCommand("namespace command outlived its deadline")
        time.sleep(0.05)


class UnavailableBackend:
    """Fail closed. Does not execute the candidate."""

    name = "unavailable"

    def run(
        self,
        argv: tuple[str, ...],
        cwd: Path,
        writable: tuple[Path, ...],
        readable: tuple[Path, ...],
        deadline: float,
        **extras,
    ) -> dict:
        del argv, cwd, writable, readable, deadline, extras
        raise ConfinementUnavailable("confinement backend unavailable")


class FixtureBackend:
    """Enforce the visible roots and minimal environment. Not a mount namespace."""

    name = "fixture"

    def run(
        self,
        argv: tuple[str, ...],
        cwd: Path,
        writable: tuple[Path, ...],
        readable: tuple[Path, ...],
        deadline: float,
        *,
        devices: tuple[Path, ...] = (),
        runtime: tuple[Path, ...] = (),
        env: dict | None = None,
    ) -> dict:
        outside = _outside_writable(argv, writable)
        if outside is not None:
            raise ConfinementUnavailable(f"path outside writable set: {outside}")
        visible = tuple(dict.fromkeys(writable + devices + readable + runtime + runtime_roots()))
        try:
            guard_dir = tempfile.mkdtemp(prefix="inferrsi-guard-")
            Path(guard_dir, "sitecustomize.py").write_text(_GUARD, encoding="utf-8")
        except OSError as exc:
            raise ConfinementUnavailable("confinement guard could not be installed") from exc
        environment = minimal_environment(
            {
                **(env or {}),
                "PYTHONPATH": guard_dir,
                "INFERRSI_VISIBLE_ROOTS": os.pathsep.join(str(path) for path in visible),
            }
        )
        return _run_local(argv, cwd, deadline, environment)


class UnshareBackend:
    """Run argv in a fresh root.

    A command that starts and exits non-zero is ``status="failed"``.
    ``ConfinementUnavailable`` means the jail never reached exec, or the command
    timed out.
    """

    name = "unshare"

    def run(
        self,
        argv: tuple[str, ...],
        cwd: Path,
        writable: tuple[Path, ...],
        readable: tuple[Path, ...],
        deadline: float,
        *,
        devices: tuple[Path, ...] = (),
        runtime: tuple[Path, ...] = (),
        env: dict | None = None,
    ) -> dict:
        if not writable:
            raise ConfinementUnavailable("refusing to run with an empty writable set")
        plan = namespace_plan(writable, readable, devices, runtime, env)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ConfinementUnavailable("execution deadline exhausted before start")
        config_path = None
        marker = None
        completed = None
        ran = False
        try:
            handle = tempfile.NamedTemporaryFile(
                prefix="inferrsi-confine-", suffix=".json", delete=False
            )
            config_path = Path(handle.name)
            handle.close()
            marker = config_path.with_name(config_path.name + ".ran")
            config_path.write_text(
                json.dumps(
                    {
                        "argv": list(argv),
                        "cwd": str(cwd),
                        "result_marker": str(marker),
                        **plan,
                    }
                ),
                encoding="utf-8",
            )
            process = subprocess.Popen(
                [
                    "unshare",
                    "--user",
                    "--map-root-user",
                    "--mount",
                    "--propagation",
                    "private",
                    "--pid",
                    "--kill-child",
                    "--",
                    *supervisor_command(config_path),
                ],
                cwd=cwd,
                env=minimal_environment(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                stdout, stderr = process.communicate(timeout=remaining)
            except subprocess.TimeoutExpired as exc:
                _kill_group(process)
                raise ConfinementUnavailable("namespace command timed out") from exc
            completed = subprocess.CompletedProcess(
                process.args, process.returncode, stdout, stderr
            )
            ran = marker.is_file() and marker.read_text(encoding="utf-8") == "armed\n"
        finally:
            if config_path is not None:
                config_path.unlink(missing_ok=True)
            if marker is not None:
                marker.unlink(missing_ok=True)
        if not ran:
            detail = "unshare confinement failed"
            if completed is not None and completed.stderr.strip():
                detail = completed.stderr.strip()
            raise ConfinementUnavailable(detail)
        status = "completed" if completed.returncode == 0 else "failed"
        return {
            "status": status,
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }


def _ensure_mount_file(target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "ab"):
        pass


def enter_namespace(config_path: str) -> None:
    """Bind only the planned paths into a tmpfs root, then chroot. Exit before exec on failure."""
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    cwd = config.get("cwd")
    if not isinstance(cwd, str) or not Path(cwd).is_absolute():
        raise SystemExit(f"refusing non-absolute cwd: {cwd!r}")
    jail = Path(tempfile.mkdtemp(prefix="inferrsi-jail-"))

    def mount(args: list[str]) -> None:
        completed = subprocess.run(["mount", *args], capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            raise SystemExit(completed.stderr.strip() or "mount failed")

    mount(["-t", "tmpfs", "tmpfs", str(jail)])
    bound: set[str] = set()
    bound_dirs: list[Path] = []
    deferred_symlinks: list[tuple[Path, Path]] = []
    for item in config["mounts"]:
        if not isinstance(item, dict):
            raise ConfinementUnavailable("invalid mount plan entry")
        source_path = _validate_normalized_absolute_path(item.get("source"), label="mount")
        source = str(source_path)
        mode = item.get("mode")
        if mode not in {"rw", "ro", "dev"}:
            raise ConfinementUnavailable(f"unsupported mount mode: {mode!r}")
        if mode == "dev":
            _validate_device_node(source_path, char_only=source in _POSIX_PSEUDO_DEVICES)
            target = jail.joinpath(*source_path.parts[1:])
            _ensure_mount_file(target)
            mount(["--bind", source, str(target)])
            bound.add(source)
            continue
        try:
            source_stat = os.lstat(source_path)
        except FileNotFoundError:
            source_stat = None
        except OSError as exc:
            raise ConfinementUnavailable(f"invalid mount source {source_path}: {exc}") from exc
        if source_stat is not None and stat.S_ISLNK(source_stat.st_mode):
            resolved, is_dir = _resolve_runtime_symlink(source_path)
            if is_dir:
                resolved_str = str(resolved)
                if resolved_str not in bound and not _covered(resolved, bound_dirs):
                    real_target = jail.joinpath(*resolved.parts[1:])
                    real_target.mkdir(parents=True, exist_ok=True)
                    mount(["--bind", resolved_str, str(real_target)])
                    if mode == "ro":
                        mount(["-o", "remount,bind,ro", str(real_target)])
                    bound.add(resolved_str)
                    bound_dirs.append(resolved)
                if not _covered(source_path, bound_dirs):
                    deferred_symlinks.append((source_path, resolved))
                continue
        target = jail.joinpath(*source_path.parts[1:])
        is_dir = source_stat is not None and stat.S_ISDIR(source_stat.st_mode)
        if is_dir:
            target.mkdir(parents=True, exist_ok=True)
        else:
            _ensure_mount_file(target)
        mount(["--bind", source, str(target)])
        if mode == "ro":
            mount(["-o", "remount,bind,ro", str(target)])
        bound.add(source)
        if is_dir:
            bound_dirs.append(source_path)

    planned_symlinks: list[tuple[Path, Path]] = list(deferred_symlinks)
    for entry in config.get("symlinks", ()):
        if not isinstance(entry, dict):
            raise ConfinementUnavailable("invalid symlink plan entry")
        link_path = _validate_normalized_absolute_path(entry.get("link"), label="symlink")
        target_path = _validate_normalized_absolute_path(
            entry.get("target"), label="symlink target"
        )
        if _is_forbidden_symlink_target(target_path):
            raise ConfinementUnavailable(f"refusing forbidden symlink target: {target_path}")
        planned_symlinks.append((link_path, target_path))

    for link_path, target_path in planned_symlinks:
        if str(target_path) not in bound and not _covered(target_path, bound_dirs):
            raise ConfinementUnavailable(
                f"refusing symlink {link_path} to unmounted target {target_path}"
            )
        jail_link = jail.joinpath(*link_path.parts[1:])
        jail_link.parent.mkdir(parents=True, exist_ok=True)
        if jail_link.is_symlink() and os.readlink(jail_link) == str(target_path):
            continue
        if jail_link.exists() or jail_link.is_symlink():
            raise ConfinementUnavailable(
                f"refusing to overwrite existing path with symlink: {link_path}"
            )
        jail_link.symlink_to(str(target_path))

    for scratch in ("/tmp", "/dev/shm"):
        if scratch in bound:
            continue
        target = jail.joinpath(*Path(scratch).parts[1:])
        target.mkdir(parents=True, exist_ok=True)
        target.chmod(0o1777)
    for pseudo in _POSIX_PSEUDO_DEVICES:
        if pseudo in bound:
            continue
        pseudo_path = Path(pseudo)
        _validate_device_node(pseudo_path, char_only=True)
        target = jail.joinpath(*pseudo_path.parts[1:])
        _ensure_mount_file(target)
        mount(["--bind", pseudo, str(target)])
        bound.add(pseudo)
    if config.get("proc"):
        (jail / "proc").mkdir(exist_ok=True)
        mount(["-t", "proc", "proc", str(jail / "proc")])
    marker_fd = os.open(
        config["result_marker"], os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o644
    )
    os.set_inheritable(marker_fd, False)
    os.chroot(jail)
    os.chdir("/")
    os.chdir(cwd)
    argv = config["argv"]
    # Replace this process. It is PID 1 of the new pid namespace; a fork would
    # leave the command at the next pid after the mount helpers.
    os.write(marker_fd, b"armed\n")
    try:
        os.execvpe(argv[0], argv, config["env"])
    except OSError as exc:
        os.lseek(marker_fd, 0, os.SEEK_SET)
        os.ftruncate(marker_fd, 0)
        os.write(marker_fd, f"exec failed: {exc}\n".encode())
        raise SystemExit(f"exec failed: {exc}") from exc


def select_backend():
    if namespaces_available():
        return UnshareBackend()
    return UnavailableBackend()


def confined_execute(
    argv: tuple[str, ...],
    cwd: Path,
    writable_paths: tuple[Path, ...],
    readable_paths: tuple[Path, ...],
    deadline: float,
    *,
    backend=None,
    device_paths: tuple[Path, ...] = (),
    runtime_paths: tuple[Path, ...] = (),
    env: dict | None = None,
) -> dict:
    """Execute argv only inside the selected boundary. Never falls back to a plain subprocess."""
    chosen = select_backend() if backend is None else backend
    resolved_cwd = Path(cwd).resolve()
    writable = tuple(Path(path).resolve() for path in writable_paths)
    readable = tuple(Path(path).resolve() for path in readable_paths)
    return chosen.run(
        tuple(argv),
        resolved_cwd,
        writable,
        readable,
        deadline,
        devices=tuple(Path(path) for path in device_paths),
        runtime=tuple(Path(path) for path in runtime_paths),
        env=env,
    )
