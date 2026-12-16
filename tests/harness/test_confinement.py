"""Confinement policy. The fixture backend is not an operating-system boundary."""

import importlib.util
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from inferrsi.harness.executor import confinement
from inferrsi.harness.executor.confinement import (
    ConfinementUnavailable,
    FixtureBackend,
    UnavailableBackend,
    UnreapedCommand,
    UnshareBackend,
    _elf_interpreter,
    _kill_group,
    _run_local,
    _shared_libraries,
    confined_execute,
    enter_namespace,
    minimal_environment,
    namespace_plan,
    namespaces_available,
    runtime_roots,
    select_backend,
    supervisor_command,
)


def test_build_write_outside_the_checkout_is_denied_and_does_not_run(tmp_path):
    checkout = tmp_path / "candidate"
    checkout.mkdir()
    ledger = tmp_path / "ledger.json"
    ledger.write_text("safe", encoding="utf-8")
    argv = (
        sys.executable,
        "-c",
        "open(__import__('sys').argv[1], 'w').write('pwned')",
        str(ledger),
    )
    with pytest.raises(ConfinementUnavailable, match="outside writable"):
        confined_execute(
            argv,
            checkout,
            (checkout,),
            (),
            time.monotonic() + 5,
            backend=FixtureBackend(),
        )
    assert ledger.read_text(encoding="utf-8") == "safe"


def test_missing_backend_refuses_without_running(tmp_path):
    marker = tmp_path / "ran"
    argv = (sys.executable, "-c", "open('ran','w').write('yes')")
    with pytest.raises(ConfinementUnavailable, match="unavailable"):
        confined_execute(
            argv,
            tmp_path,
            (tmp_path,),
            (),
            time.monotonic() + 5,
            backend=UnavailableBackend(),
        )
    assert not marker.exists()


def test_select_backend_fails_closed_when_namespaces_are_disabled(monkeypatch):
    monkeypatch.setattr("inferrsi.harness.executor.confinement.namespaces_available", lambda: False)
    assert isinstance(select_backend(), UnavailableBackend)


def test_unshare_failure_does_not_fall_back(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setenv("SECRET_CANARY", "CANARY-ENV")
    real_popen = subprocess.Popen

    class FailedUnshare:
        def __init__(self, argv):
            self.args = argv
            self.returncode = None
            calls.append(json.loads(Path(argv[-1]).read_text(encoding="utf-8")))

        def communicate(self, timeout=None):
            del timeout
            self.returncode = 1
            return "", "unshare failed"

    def fake_popen(argv, **kwargs):
        if argv and argv[0] == "unshare":
            return FailedUnshare(argv)
        return real_popen(argv, **kwargs)

    monkeypatch.setattr("inferrsi.harness.executor.confinement.subprocess.Popen", fake_popen)
    with pytest.raises(ConfinementUnavailable, match="unshare failed"):
        UnshareBackend().run(
            (sys.executable, "-c", "print('should-not-run')"),
            tmp_path,
            (tmp_path,),
            (),
            time.monotonic() + 5,
        )
    assert calls
    assert "SECRET_CANARY" not in calls[0]["env"]
    assert "/" not in {item["source"] for item in calls[0]["mounts"]}


_LATE_CHILD = """
import pathlib, sys, time
pathlib.Path(sys.argv[1], "started").write_text("1")
time.sleep(float(sys.argv[2]))
pathlib.Path(sys.argv[1], "late").write_text("1")
"""


def _assert_unshare_timeout_kills_child(tmp_path, monkeypatch, *, start_new_session):
    real_popen = subprocess.Popen
    (tmp_path / "child.py").write_text(_LATE_CHILD, encoding="utf-8")
    child = [str(tmp_path / "child.py"), str(tmp_path), "1.5"]
    popen_options = ", start_new_session=True" if start_new_session else ""
    payload = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, *{child!r}]{popen_options})\n"
        "time.sleep(30)\n"
    )

    def fake_popen(argv, **kwargs):
        if argv and argv[0] == "unshare":
            argv = [sys.executable, "-c", payload]
        return real_popen(argv, **kwargs)

    monkeypatch.setattr("inferrsi.harness.executor.confinement.subprocess.Popen", fake_popen)
    with pytest.raises(ConfinementUnavailable, match="timed out"):
        UnshareBackend().run(
            (sys.executable, "-c", "print('unused')"),
            tmp_path,
            (tmp_path,),
            (),
            time.monotonic() + 1,
        )
    time.sleep(2)
    assert (tmp_path / "started").exists()
    assert not (tmp_path / "late").exists()


def test_unshare_timeout_kills_the_whole_process_group(tmp_path, monkeypatch):
    _assert_unshare_timeout_kills_child(tmp_path, monkeypatch, start_new_session=False)


def test_unshare_timeout_kills_a_direct_child_that_left_the_session(tmp_path, monkeypatch):
    _assert_unshare_timeout_kills_child(tmp_path, monkeypatch, start_new_session=True)


def test_a_group_that_never_empties_is_reported_unreaped(monkeypatch):
    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    real_killpg = os.killpg

    def killpg(pgid, sig):
        if sig != 0:
            real_killpg(pgid, sig)

    monkeypatch.setattr(confinement, "_REAP_SECONDS", 0.2)
    monkeypatch.setattr(confinement.os, "killpg", killpg)
    with pytest.raises(UnreapedCommand):
        _kill_group(process)


def test_supervisor_ignores_a_shadow_package_in_the_candidate(tmp_path):
    shadow = tmp_path / "candidate"
    executor = shadow / "inferrsi" / "harness" / "executor"
    executor.mkdir(parents=True)
    canary = tmp_path / "shadow-imported"
    (shadow / "inferrsi" / "__init__.py").write_text(
        f"open({str(canary)!r}, 'w').write('1')\n", encoding="utf-8"
    )
    (executor.parent / "__init__.py").touch()
    (executor / "__init__.py").touch()
    (executor / "confinement.py").write_text(
        "def enter_namespace(path):\n    raise SystemExit('shadow')\n", encoding="utf-8"
    )
    completed = subprocess.run(
        supervisor_command(tmp_path / "missing.json"),
        cwd=shadow,
        env={**minimal_environment(), "PYTHONPATH": str(shadow)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode != 0
    assert not canary.exists()
    assert "shadow" not in completed.stderr
    assert "FileNotFoundError" in completed.stderr
    assert str(Path(confinement.__file__).resolve()) in completed.stderr


def test_namespace_plan_includes_the_loader_but_not_a_private_file(tmp_path, monkeypatch):
    monkeypatch.setenv("SECRET_CANARY", "CANARY-ENV")
    private = tmp_path / "private"
    private.mkdir()
    (private / "canary.txt").write_text("CANARY-FILE", encoding="utf-8")
    plan = namespace_plan((tmp_path / "work",), ())
    sources = {item["source"] for item in plan["mounts"]}
    interpreter = _elf_interpreter(Path(sys.executable))
    assert interpreter is not None
    assert interpreter in sources or any(
        Path(interpreter).is_relative_to(Path(source)) for source in sources
    )
    assert "/" not in sources
    assert str(private) not in sources
    assert "SECRET_CANARY" not in plan["env"]


def _assert_runtime_roots_exclude_broad_hosts(roots, *, prefix, base_prefix, stdlib):
    del base_prefix
    assert Path("/") not in roots
    assert Path("/usr") not in roots
    stdlib_path = Path(stdlib).resolve()
    assert any(root == stdlib_path or stdlib_path.is_relative_to(root) for root in roots)
    prefix_path = Path(prefix).resolve()
    # Virtualenv prefix must stay visible; a system prefix of /usr is skipped on purpose.
    if prefix_path not in {Path("/"), Path("/usr")}:
        assert prefix_path in roots


def test_runtime_roots_include_stdlib_without_mounting_usr():
    import sysconfig

    _assert_runtime_roots_exclude_broad_hosts(
        runtime_roots(),
        prefix=sys.prefix,
        base_prefix=sys.base_prefix,
        stdlib=sysconfig.get_path("stdlib"),
    )


def test_runtime_roots_under_system_python_exclude_usr():
    """System interpreters often use prefix=/usr; that tree must not be mounted whole."""
    system = Path("/usr/bin/python3")
    if not system.is_file():
        pytest.skip("no /usr/bin/python3")
    probe = subprocess.run(
        [
            str(system),
            "-c",
            "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        pytest.skip("/usr/bin/python3 is older than Python 3.10")
    if Path(sys.executable).resolve() == system.resolve() and Path(sys.prefix).resolve() == Path(
        "/usr"
    ):
        # Already covered by the current-interpreter test above.
        import sysconfig

        _assert_runtime_roots_exclude_broad_hosts(
            runtime_roots(),
            prefix=sys.prefix,
            base_prefix=sys.base_prefix,
            stdlib=sysconfig.get_path("stdlib"),
        )
        return
    repo = Path(__file__).resolve().parents[2]
    script = (
        "import json, sys, sysconfig\n"
        "sys.path[:0] = %r\n"
        "from inferrsi.harness.executor.confinement import runtime_roots\n"
        "print(json.dumps({\n"
        "  'roots': [str(p) for p in runtime_roots()],\n"
        "  'prefix': sys.prefix,\n"
        "  'base_prefix': sys.base_prefix,\n"
        "  'stdlib': sysconfig.get_path('stdlib'),\n"
        "}))\n" % [str(repo / "src"), str(repo)]
    )
    completed = subprocess.run(
        [str(system), "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    _assert_runtime_roots_exclude_broad_hosts(
        [Path(item) for item in payload["roots"]],
        prefix=payload["prefix"],
        base_prefix=payload["base_prefix"],
        stdlib=payload["stdlib"],
    )


@pytest.mark.skipif(not namespaces_available(), reason="user namespaces are unavailable")
def test_unshare_from_venv_can_import_encodings(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    record = UnshareBackend().run(
        (sys.executable, "-c", "import encodings; print(encodings.__file__)"),
        work,
        (work,),
        (),
        time.monotonic() + 30,
    )
    assert record["status"] == "completed"
    assert "encodings" in record["stdout"]


@pytest.mark.skipif(not namespaces_available(), reason="user namespaces are unavailable")
def test_unshare_command_exit_is_a_failed_record(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    record = UnshareBackend().run(
        (sys.executable, "-c", "raise SystemExit(1)"),
        work,
        (work,),
        (),
        time.monotonic() + 30,
    )
    assert record["status"] == "failed"
    assert record["returncode"] == 1


@pytest.mark.skipif(not namespaces_available(), reason="user namespaces are unavailable")
def test_unshare_missing_executable_stays_unavailable(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(ConfinementUnavailable, match="exec failed"):
        UnshareBackend().run(
            ("/no/such/inferrsi-command",),
            work,
            (work,),
            (),
            time.monotonic() + 30,
        )


@pytest.mark.skipif(not namespaces_available(), reason="user namespaces are unavailable")
def test_unshare_starts_python_and_hides_a_private_canary(tmp_path, monkeypatch):
    monkeypatch.setenv("SECRET_CANARY", "CANARY-ENV")
    private = tmp_path / "private"
    private.mkdir()
    (private / "canary.txt").write_text("CANARY-FILE", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    script = (
        "import os\n"
        "print('STARTED')\n"
        "print(os.environ.get('SECRET_CANARY', ''))\n"
        "print(os.path.exists(%r))\n" % str(private / "canary.txt")
    )
    record = UnshareBackend().run(
        (sys.executable, "-c", script),
        work,
        (work,),
        (),
        time.monotonic() + 30,
    )
    assert record["status"] == "completed"
    assert "STARTED" in record["stdout"]
    assert "CANARY-ENV" not in record["stdout"]
    assert "True" not in record["stdout"]


@pytest.mark.skipif(not namespaces_available(), reason="user namespaces are unavailable")
def test_unshare_timeout_leaves_no_detached_child(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "child.py").write_text(_LATE_CHILD, encoding="utf-8")
    script = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, {str(work / 'child.py')!r}, {str(work)!r}, '4'], "
        "start_new_session=True)\n"
        "time.sleep(30)\n"
    )
    with pytest.raises(ConfinementUnavailable, match="timed out"):
        UnshareBackend().run(
            (sys.executable, "-c", script),
            work,
            (work,),
            (),
            time.monotonic() + 3,
        )
    time.sleep(3)
    assert (work / "started").exists()
    assert not (work / "late").exists()


@pytest.mark.skipif(not namespaces_available(), reason="user namespaces are unavailable")
def test_unshare_timeout_kills_a_pid_1_that_left_the_session(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "child.py").write_text(_LATE_CHILD, encoding="utf-8")
    script = (
        "import os, subprocess, sys, time\n"
        "os.setsid()\n"
        f"subprocess.Popen([sys.executable, {str(work / 'child.py')!r}, {str(work)!r}, '4'])\n"
        "time.sleep(30)\n"
    )
    with pytest.raises(ConfinementUnavailable, match="timed out"):
        UnshareBackend().run(
            (sys.executable, "-c", script),
            work,
            (work,),
            (),
            time.monotonic() + 3,
        )
    time.sleep(3)
    assert (work / "started").exists()
    assert not (work / "late").exists()


def test_blocked_unshare_reports_namespaces_unavailable(monkeypatch):
    real = Path.read_text

    def fake_read(self, *args, **kwargs):
        if self.name == "max_user_namespaces":
            return "1"
        return real(self, *args, **kwargs)

    def blocked(argv, **kwargs):
        del kwargs
        return subprocess.CompletedProcess(argv, 1, stderr=b"Operation not permitted")

    monkeypatch.setattr(Path, "read_text", fake_read)
    monkeypatch.setattr("inferrsi.harness.executor.confinement.subprocess.run", blocked)
    assert namespaces_available() is False


def test_namespace_plan_keeps_host_root_and_secrets_out(tmp_path, monkeypatch):
    monkeypatch.setenv("SECRET_CANARY", "CANARY-ENV")
    plan = namespace_plan((tmp_path / "writable",), (tmp_path / "readable",))
    assert "/" not in {item["source"] for item in plan["mounts"]}
    assert "SECRET_CANARY" not in plan["env"]
    assert str(tmp_path / "private") not in {item["source"] for item in plan["mounts"]}


def test_build_and_trial_cannot_see_private_canaries(tmp_path, monkeypatch):
    monkeypatch.setenv("SECRET_CANARY", "CANARY-ENV")
    private = tmp_path / "private"
    private.mkdir()
    (private / "canary.txt").write_text("CANARY-FILE", encoding="utf-8")
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    trial = tmp_path / "trial"
    trial.mkdir()
    script = (
        "import os\n"
        "print(os.environ.get('SECRET_CANARY', ''))\n"
        "try:\n"
        "    print(open(%r).read())\n"
        "except PermissionError:\n"
        "    print('FILE-HIDDEN')\n" % str(private / "canary.txt")
    )
    argv = (sys.executable, "-c", script)
    backend = FixtureBackend()
    stages = (
        confined_execute(argv, checkout, (checkout,), (), time.monotonic() + 10, backend=backend),
        confined_execute(
            argv, checkout, (trial,), (checkout,), time.monotonic() + 10, backend=backend
        ),
    )
    for record in stages:
        assert record["status"] == "completed"
        assert "CANARY-ENV" not in record["stdout"]
        assert "CANARY-FILE" not in record["stdout"]
        assert "FILE-HIDDEN" in record["stdout"]


def test_namespace_plan_binds_device_nodes_and_asks_for_a_fresh_proc(tmp_path):
    runtime = tmp_path / "driver"
    runtime.mkdir()
    plan = namespace_plan(
        (tmp_path / "work",),
        (),
        devices=(Path("/dev/null"),),
        runtime=(runtime,),
        env={"CUDA_VISIBLE_DEVICES": "0"},
    )
    modes = {item["source"]: item["mode"] for item in plan["mounts"]}
    assert modes["/dev/null"] == "dev"
    assert modes[str(runtime)] == "ro"
    assert "/proc" not in modes
    assert plan["proc"] is True
    assert plan["env"]["CUDA_VISIBLE_DEVICES"] == "0"
    assert namespace_plan((tmp_path / "work",), ())["proc"] is False


@pytest.mark.skipif(not namespaces_available(), reason="user namespaces are unavailable")
def test_unshare_binds_a_device_node_with_a_fresh_proc_and_scratch_dirs(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    script = (
        "import os, stat\n"
        "open('/dev/null', 'w').write('x')\n"
        "open('/tmp/x', 'w').write('x')\n"
        "open('/dev/shm/x', 'w').write('x')\n"
        "print('PID', os.getpid())\n"
        "print('DEV', sorted(os.listdir('/dev')))\n"
        "print('PROC', os.path.isdir('/proc/self'))\n"
        "print('TMP', oct(stat.S_IMODE(os.stat('/tmp').st_mode)))\n"
        "print('ENV', os.environ.get('GPU_PICK'))\n"
    )
    record = UnshareBackend().run(
        (sys.executable, "-c", script),
        work,
        (work,),
        (),
        time.monotonic() + 30,
        devices=(Path("/dev/null"),),
        env={"GPU_PICK": "7"},
    )
    assert record["status"] == "completed"
    lines = record["stdout"].splitlines()
    assert "PID 1" in lines
    assert "DEV ['null', 'shm', 'urandom', 'zero']" in lines
    assert "PROC True" in lines
    assert "TMP 0o1777" in lines
    assert "ENV 7" in lines


def _gpu_ready() -> bool:
    return (
        namespaces_available()
        and Path("/dev/nvidiactl").exists()
        and importlib.util.find_spec("torch") is not None
    )


@pytest.mark.skipif(not _gpu_ready(), reason="needs user namespaces, an NVIDIA GPU and torch")
def test_unshare_gpu_trial_sees_only_the_held_device(tmp_path):
    device = os.environ.get("INFERRSI_GPU_TEST_DEVICE", "0")
    nodes = tuple(
        path
        for path in (
            Path(f"/dev/nvidia{device}"),
            Path("/dev/nvidiactl"),
            Path("/dev/nvidia-uvm"),
            Path("/dev/nvidia-uvm-tools"),
            Path("/dev/zero"),
            Path("/dev/urandom"),
        )
        if path.exists()
    )
    found = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True, check=False)
    libraries = sorted(
        {
            str(Path(line.split("=>")[-1].strip()).parent)
            for line in found.stdout.splitlines()
            if "libcuda.so" in line or "libnvidia-ml.so" in line
        }
    )
    work = tmp_path / "work"
    work.mkdir()
    script = (
        "import os, torch\n"
        "x = torch.ones(256, 256, device='cuda')\n"
        "print('COUNT', torch.cuda.device_count())\n"
        "print('SUM', float((x @ x).sum()))\n"
        "print('NODES', sorted(n for n in os.listdir('/dev') if n[6:].isdigit()))\n"
    )
    record = UnshareBackend().run(
        (sys.executable, "-c", script),
        work,
        (work,),
        (),
        time.monotonic() + 300,
        devices=nodes,
        runtime=tuple(Path(item) for item in libraries),
        env={"HOME": "/tmp"},
    )
    assert record["status"] == "completed", record
    lines = record["stdout"].splitlines()
    assert "COUNT 1" in lines
    assert f"SUM {256.0 * 256 * 256}" in lines
    assert f"NODES ['nvidia{device}']" in lines


def test_run_local_timeout_decodes_flushed_stdout_and_stderr_bytes(tmp_path, monkeypatch):
    script = (
        "import sys, time\n"
        "sys.stdout.buffer.write(b'flushed-out\\xff\\n')\n"
        "sys.stdout.buffer.flush()\n"
        "sys.stderr.buffer.write(b'flushed-err\\n')\n"
        "sys.stderr.buffer.flush()\n"
        "time.sleep(30)\n"
    )
    record = _run_local(
        (sys.executable, "-c", script),
        tmp_path,
        time.monotonic() + 0.5,
        minimal_environment(),
    )
    assert record["status"] == "timeout"
    assert record["returncode"] is None
    assert isinstance(record["stdout"], str)
    assert isinstance(record["stderr"], str)
    assert record["stdout"] == "flushed-out\ufffd\n"
    assert record["stderr"] == "flushed-err\n"

    def fake_run(*args, **kwargs):
        del args, kwargs
        raise subprocess.TimeoutExpired(["cmd"], 1, output="already-text", stderr=None)

    monkeypatch.setattr(confinement.subprocess, "run", fake_run)
    preserved = _run_local(("cmd",), tmp_path, time.monotonic() + 5, minimal_environment())
    assert preserved == {
        "status": "timeout",
        "returncode": None,
        "stdout": "already-text",
        "stderr": "",
    }


def test_confined_execute_resolves_symlinked_cwd_before_calling_backend(tmp_path):
    real_work = tmp_path / "real-work"
    real_work.mkdir()
    link_work = tmp_path / "link-work"
    link_work.symlink_to(real_work)
    seen = {}

    class Recording:
        name = "recording"

        def run(self, argv, cwd, writable, readable, deadline, **extras):
            seen["argv"] = argv
            seen["cwd"] = cwd
            seen["writable"] = writable
            seen["readable"] = readable
            del deadline, extras
            return {"status": "completed", "returncode": 0, "stdout": "", "stderr": ""}

    record = confined_execute(
        (sys.executable, "-c", "pass"),
        link_work,
        (link_work,),
        (link_work,),
        time.monotonic() + 5,
        backend=Recording(),
    )
    assert record["status"] == "completed"
    expected = real_work.resolve()
    assert seen["cwd"] == expected
    assert seen["writable"] == (expected,)
    assert seen["readable"] == (expected,)


def test_enter_namespace_rejects_relative_cwd_before_arming_and_chdirs_root_after_chroot(
    tmp_path, monkeypatch
):
    events: list[tuple[str, object]] = []
    monkeypatch.setattr(
        confinement.subprocess,
        "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, "", ""),
    )
    monkeypatch.setattr(confinement.os, "chroot", lambda path: events.append(("chroot", path)))
    monkeypatch.setattr(confinement.os, "chdir", lambda path: events.append(("chdir", path)))
    monkeypatch.setattr(
        confinement.os,
        "execvpe",
        lambda file, args, env: events.append(("execvpe", file)),
    )

    for index, bad_cwd in enumerate(("relative/work", ".", "")):
        marker = tmp_path / f"marker-bad-{index}"
        config = tmp_path / f"config-bad-{index}.json"
        config.write_text(
            json.dumps(
                {
                    "argv": ["/bin/true"],
                    "cwd": bad_cwd,
                    "result_marker": str(marker),
                    "mounts": [],
                    "env": {},
                    "proc": False,
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(SystemExit, match="non-absolute cwd"):
            enter_namespace(str(config))
        assert events == []
        assert not marker.exists()

    work = (tmp_path / "work").resolve()
    work.mkdir()
    fake_jail = tmp_path / "fake-jail"
    fake_jail.mkdir()
    marker = tmp_path / "marker-ok"
    config = tmp_path / "config-ok.json"
    config.write_text(
        json.dumps(
            {
                "argv": ["/bin/true"],
                "cwd": str(work),
                "result_marker": str(marker),
                "mounts": [],
                "env": {},
                "proc": False,
            }
        ),
        encoding="utf-8",
    )
    armed_at_exec: list[str] = []
    opened_fds: list[int] = []
    real_open = os.open

    def tracking_open(path, flags, mode=0o777):
        fd = real_open(path, flags, mode)
        opened_fds.append(fd)
        return fd

    def fake_execvpe(file, args, env):
        del args, env
        armed_at_exec.append(marker.read_text(encoding="utf-8"))
        events.append(("execvpe", file))

    monkeypatch.setattr(confinement.tempfile, "mkdtemp", lambda prefix="": str(fake_jail))
    monkeypatch.setattr(confinement.os, "open", tracking_open)
    monkeypatch.setattr(confinement.os, "execvpe", fake_execvpe)
    try:
        enter_namespace(str(config))
    finally:
        for fd in opened_fds:
            os.close(fd)

    assert events == [
        ("chroot", fake_jail),
        ("chdir", "/"),
        ("chdir", str(work)),
        ("execvpe", "/bin/true"),
    ]
    assert armed_at_exec == ["armed\n"]


def test_unshare_backend_relative_cwd_fails_unarmed_as_unavailable(tmp_path, monkeypatch):
    rel_work = tmp_path / "rel"
    rel_work.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(confinement, "runtime_files", lambda: ())
    real_popen = subprocess.Popen

    def direct_supervisor(argv, **kwargs):
        if argv and argv[0] == "unshare":
            argv = argv[argv.index("--") + 1 :]
        return real_popen(argv, **kwargs)

    monkeypatch.setattr(confinement.subprocess, "Popen", direct_supervisor)
    with pytest.raises(ConfinementUnavailable, match="non-absolute cwd"):
        UnshareBackend().run(
            (sys.executable, "-c", "print('should-not-run')"),
            Path("rel"),
            (rel_work.resolve(),),
            (),
            time.monotonic() + 10,
        )


def test_shared_libraries_raises_unavailable_when_ldd_missing_and_ignores_malformed_lines(
    tmp_path, monkeypatch
):
    target = tmp_path / "python"

    def missing_ldd(*args, **kwargs):
        del args, kwargs
        raise FileNotFoundError(2, "No such file or directory", "ldd")

    monkeypatch.setattr(confinement.subprocess, "run", missing_ldd)
    with pytest.raises(ConfinementUnavailable, match="ldd unavailable"):
        _shared_libraries(target)

    sample = (
        "\n"
        "   \n"
        "\tlinux-vdso.so.1 (0x00007fff00000000)\n"
        "\tlibfoo.so =>\n"
        "\tlibbar.so =>   \n"
        "\tlibmissing.so => not found\n"
        "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f0000000000)\n"
        "\t/lib64/ld-linux-x86-64.so.2 (0x00007f0000001000)\n"
    )
    monkeypatch.setattr(
        confinement.subprocess,
        "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, sample, ""),
    )
    assert _shared_libraries(target) == (
        "/lib/x86_64-linux-gnu/libc.so.6",
        "/lib64/ld-linux-x86-64.so.2",
    )


def _run_mocked_enter_namespace(tmp_path, monkeypatch, payload, *, name="case"):
    work = (tmp_path / f"work-{name}").resolve()
    work.mkdir(exist_ok=True)
    fake_jail = (tmp_path / f"jail-{name}").resolve()
    fake_jail.mkdir(exist_ok=True)
    marker = (tmp_path / f"marker-{name}").resolve()
    config_file = (tmp_path / f"config-{name}.json").resolve()
    full_payload = {
        "argv": ["/bin/true"],
        "cwd": str(work),
        "result_marker": str(marker),
        "mounts": [],
        "env": {},
        "proc": False,
        **payload,
    }
    config_file.write_text(json.dumps(full_payload), encoding="utf-8")
    mount_calls: list[list[str]] = []
    events: list[tuple[str, object]] = []
    opened_fds: list[int] = []
    real_open = os.open

    def fake_run(argv, **kwargs):
        del kwargs
        mount_calls.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, "", "")

    def tracking_open(path, flags, mode=0o777, *args, **kwargs):
        fd = real_open(path, flags, mode, *args, **kwargs)
        if os.fspath(path) == str(marker):
            opened_fds.append(fd)
        return fd

    with monkeypatch.context() as mp:
        mp.setattr(confinement.subprocess, "run", fake_run)
        mp.setattr(confinement.tempfile, "mkdtemp", lambda prefix="": str(fake_jail))
        mp.setattr(confinement.os, "open", tracking_open)
        mp.setattr(confinement.os, "chroot", lambda path: events.append(("chroot", path)))
        mp.setattr(confinement.os, "chdir", lambda path: events.append(("chdir", path)))
        mp.setattr(
            confinement.os, "execvpe", lambda file, args, env: events.append(("execvpe", file))
        )
        try:
            enter_namespace(str(config_file))
        finally:
            for fd in opened_fds:
                os.close(fd)
    return fake_jail, mount_calls, events, marker


def test_runtime_symlinks_bind_resolved_target_ro_and_recreate_jail_symlink(tmp_path, monkeypatch):
    monkeypatch.setattr(confinement, "runtime_files", lambda: ())
    work = (tmp_path / "work").resolve()
    work.mkdir()
    plain_dir = (tmp_path / "plain").resolve()
    plain_dir.mkdir()
    plain_plan = namespace_plan((work,), (), runtime=(plain_dir,))
    assert "symlinks" not in plain_plan
    assert {"source": str(plain_dir), "mode": "ro"} in plain_plan["mounts"]

    toolkit = (tmp_path / "toolkit").resolve()
    real_dir = toolkit / "v1.2"
    real_dir.mkdir(parents=True)
    abs_link = toolkit / "latest"
    abs_link.symlink_to(real_dir)
    rel_link = toolkit / "current"
    rel_link.symlink_to("v1.2")

    real_file = toolkit / "libfoo.so.1.2"
    real_file.write_text("so", encoding="utf-8")
    file_link = toolkit / "libfoo.so"
    file_link.symlink_to(real_file)

    plan = namespace_plan((work,), (), runtime=(abs_link, rel_link, file_link))
    mount_sources = {item["source"]: item["mode"] for item in plan["mounts"]}
    assert mount_sources[str(real_dir)] == "ro"
    assert mount_sources[str(real_file)] == "ro"
    assert str(abs_link) not in mount_sources
    assert str(rel_link) not in mount_sources
    assert str(file_link) not in mount_sources
    assert plan["symlinks"] == [
        {"link": str(abs_link), "target": str(real_dir)},
        {"link": str(rel_link), "target": str(real_dir)},
        {"link": str(file_link), "target": str(real_file)},
    ]

    jail, mounts, events, marker = _run_mocked_enter_namespace(
        tmp_path, monkeypatch, plan, name="planned-symlink"
    )
    jail_real_dir = jail.joinpath(*real_dir.parts[1:])
    jail_real_file = jail.joinpath(*real_file.parts[1:])
    assert jail_real_dir.is_dir() and not jail_real_dir.is_symlink()
    assert jail_real_file.is_file() and not jail_real_file.is_symlink()
    assert ["mount", "--bind", str(real_dir), str(jail_real_dir)] in mounts
    assert ["mount", "-o", "remount,bind,ro", str(jail_real_dir)] in mounts
    assert ["mount", "--bind", str(real_file), str(jail_real_file)] in mounts
    assert ["mount", "-o", "remount,bind,ro", str(jail_real_file)] in mounts
    for link in (abs_link, rel_link, file_link):
        assert not any(call[1:3] == ["--bind", str(link)] for call in mounts)
    assert os.readlink(jail.joinpath(*abs_link.parts[1:])) == str(real_dir)
    assert os.readlink(jail.joinpath(*rel_link.parts[1:])) == str(real_dir)
    assert os.readlink(jail.joinpath(*file_link.parts[1:])) == str(real_file)
    assert marker.read_text(encoding="utf-8") == "armed\n"
    assert events[-1] == ("execvpe", "/bin/true")

    direct_jail, direct_mounts, _, _ = _run_mocked_enter_namespace(
        tmp_path,
        monkeypatch,
        {"mounts": [{"source": str(abs_link), "mode": "ro"}]},
        name="direct-symlink",
    )
    direct_real = direct_jail.joinpath(*real_dir.parts[1:])
    assert direct_real.is_dir() and not direct_real.is_symlink()
    assert ["mount", "--bind", str(real_dir), str(direct_real)] in direct_mounts
    assert ["mount", "-o", "remount,bind,ro", str(direct_real)] in direct_mounts
    assert not any(call[1:3] == ["--bind", str(abs_link)] for call in direct_mounts)
    assert os.readlink(direct_jail.joinpath(*abs_link.parts[1:])) == str(real_dir)


def test_runtime_symlinks_reject_dangling_loops_relative_and_forbidden_targets(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(confinement, "runtime_files", lambda: ())
    work = (tmp_path / "work").resolve()
    work.mkdir()

    dangling = (tmp_path / "dangling").resolve()
    dangling.symlink_to(tmp_path / "missing")
    self_loop = (tmp_path / "self-loop").resolve()
    self_loop.symlink_to(self_loop)
    loop_a = (tmp_path / "loop-a").resolve()
    loop_b = (tmp_path / "loop-b").resolve()
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    fifo = (tmp_path / "runtime.fifo").resolve()
    os.mkfifo(fifo)
    fifo_link = (tmp_path / "fifo-link").resolve()
    fifo_link.symlink_to(fifo)

    forbidden_links = []
    for idx, root in enumerate(("/", "/usr", "/etc", "/dev")):
        link = (tmp_path / f"forbidden-{idx}").resolve()
        link.symlink_to(root)
        forbidden_links.append(link)

    bad_paths = [
        dangling,
        self_loop,
        loop_a,
        fifo_link,
        *forbidden_links,
        Path("relative/latest"),
        Path(f"{work}/sub/../latest"),
        Path(f"//{str(work).lstrip('/')}/latest"),
    ]
    for idx, bad in enumerate(bad_paths):
        with pytest.raises(ConfinementUnavailable):
            namespace_plan((work,), (), runtime=(bad,))
        with pytest.raises(ConfinementUnavailable):
            _run_mocked_enter_namespace(
                tmp_path,
                monkeypatch,
                {"mounts": [{"source": str(bad), "mode": "ro"}]},
                name=f"bad-mount-{idx}",
            )
        assert not (tmp_path / f"marker-bad-mount-{idx}").exists()

    real_dir = (tmp_path / "v1").resolve()
    real_dir.mkdir()
    bad_symlink_entries = [
        {"link": "relative/latest", "target": str(real_dir)},
        {"link": str(tmp_path / "latest"), "target": "v1"},
        {"link": str(tmp_path / "latest"), "target": f"{tmp_path}/sub/../v1"},
        {"link": str(tmp_path / "latest"), "target": "/etc"},
        {"link": str(tmp_path / "latest"), "target": str(tmp_path / "unmounted")},
    ]
    for idx, entry in enumerate(bad_symlink_entries):
        with pytest.raises(ConfinementUnavailable):
            _run_mocked_enter_namespace(
                tmp_path,
                monkeypatch,
                {
                    "mounts": [{"source": str(real_dir), "mode": "ro"}],
                    "symlinks": [entry],
                },
                name=f"bad-symlink-entry-{idx}",
            )
        assert not (tmp_path / f"marker-bad-symlink-entry-{idx}").exists()


def test_device_mode_enforces_lstat_char_or_block_in_plan_and_enter_namespace(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(confinement, "runtime_files", lambda: ())
    work = (tmp_path / "work").resolve()
    work.mkdir()

    dev_link = (tmp_path / "dev-link").resolve()
    dev_link.symlink_to("/dev/null")
    reg_file = (tmp_path / "regular").resolve()
    reg_file.write_text("not-a-device", encoding="utf-8")
    directory = (tmp_path / "dir").resolve()
    directory.mkdir()
    fifo = (tmp_path / "pipe").resolve()
    os.mkfifo(fifo)
    missing = (tmp_path / "missing-dev").resolve()

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="irsi-sock-") as sock_dir:
        sock_path = Path(sock_dir) / "s"
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.bind(str(sock_path))
            bad_devices = [
                dev_link,
                reg_file,
                directory,
                fifo,
                sock_path,
                missing,
                Path("dev/null"),
                Path("/dev/../dev/null"),
            ]
            for idx, bad in enumerate(bad_devices):
                with pytest.raises(ConfinementUnavailable):
                    namespace_plan((work,), (), devices=(bad,))
                with pytest.raises(ConfinementUnavailable):
                    _run_mocked_enter_namespace(
                        tmp_path,
                        monkeypatch,
                        {"mounts": [{"source": str(bad), "mode": "dev"}]},
                        name=f"bad-dev-{idx}",
                    )
                assert not (tmp_path / f"marker-bad-dev-{idx}").exists()
        finally:
            sock.close()

    real_lstat = os.lstat
    fake_block = Path("/dev/fake-block0")
    block_stat = os.stat_result((stat.S_IFBLK | 0o600, 0, 0, 1, 0, 0, 0, 0, 0, 0))

    def fake_lstat(path, *args, **kwargs):
        if os.fspath(path) == str(fake_block):
            return block_stat
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(confinement.os, "lstat", fake_lstat)
    plan = namespace_plan((work,), (), devices=(Path("/dev/null"), fake_block))
    modes = {item["source"]: item["mode"] for item in plan["mounts"]}
    assert modes["/dev/null"] == "dev"
    assert modes[str(fake_block)] == "dev"
    jail, mounts, _, marker = _run_mocked_enter_namespace(
        tmp_path, monkeypatch, plan, name="good-dev"
    )
    assert ["mount", "--bind", str(fake_block), str(jail / "dev" / "fake-block0")] in mounts
    assert marker.read_text(encoding="utf-8") == "armed\n"


def test_enter_namespace_binds_posix_pseudo_devices_skips_bound_and_fails_closed(
    tmp_path, monkeypatch
):
    jail, mounts, _, marker = _run_mocked_enter_namespace(
        tmp_path, monkeypatch, {"mounts": []}, name="pseudo-default"
    )
    for pseudo in ("/dev/null", "/dev/zero", "/dev/urandom"):
        target = str(jail.joinpath(*Path(pseudo).parts[1:]))
        bind_calls = [call for call in mounts if call == ["mount", "--bind", pseudo, target]]
        assert len(bind_calls) == 1
        assert ["mount", "-o", "remount,bind,ro", target] not in mounts
    assert marker.read_text(encoding="utf-8") == "armed\n"

    jail_skip, mounts_skip, _, _ = _run_mocked_enter_namespace(
        tmp_path,
        monkeypatch,
        {
            "mounts": [
                {"source": "/dev/null", "mode": "dev"},
                {"source": "/dev/zero", "mode": "dev"},
            ]
        },
        name="pseudo-skip",
    )
    for pseudo in ("/dev/null", "/dev/zero", "/dev/urandom"):
        target = str(jail_skip.joinpath(*Path(pseudo).parts[1:]))
        bind_calls = [call for call in mounts_skip if call == ["mount", "--bind", pseudo, target]]
        assert len(bind_calls) == 1

    real_lstat = os.lstat
    reg_file = tmp_path / "pseudo-reg"
    reg_file.write_text("x", encoding="utf-8")
    sym_file = tmp_path / "pseudo-sym"
    sym_file.symlink_to("/dev/null")
    fifo_file = tmp_path / "pseudo-fifo"
    os.mkfifo(fifo_file)
    bad_pseudo_cases = [
        ("missing", "/dev/urandom", FileNotFoundError(2, "No such file", "/dev/urandom")),
        ("symlink", "/dev/zero", real_lstat(sym_file)),
        ("regular", "/dev/zero", real_lstat(reg_file)),
        ("block", "/dev/zero", os.stat_result((stat.S_IFBLK | 0o666, 0, 0, 1, 0, 0, 0, 0, 0, 0))),
        ("fifo", "/dev/urandom", real_lstat(fifo_file)),
    ]
    for label, target_dev, replacement in bad_pseudo_cases:

        def fake_lstat(path, *args, _dev=target_dev, _rep=replacement, **kwargs):
            if os.fspath(path) == _dev:
                if isinstance(_rep, BaseException):
                    raise _rep
                return _rep
            return real_lstat(path, *args, **kwargs)

        monkeypatch.setattr(confinement.os, "lstat", fake_lstat)
        with pytest.raises(ConfinementUnavailable):
            _run_mocked_enter_namespace(
                tmp_path, monkeypatch, {"mounts": []}, name=f"pseudo-bad-{label}"
            )
        assert not (tmp_path / f"marker-pseudo-bad-{label}").exists()
