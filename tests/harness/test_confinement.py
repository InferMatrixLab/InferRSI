"""Confinement policy. The fixture backend is not an operating-system boundary."""

import importlib.util
import json
import os
import subprocess
import sys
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
        assert any(root == prefix_path or prefix_path.is_relative_to(root) for root in roots)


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
    assert "DEV ['null', 'shm']" in lines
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


def test_namespace_plan_preserves_nested_mode_transitions_parent_before_child(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(confinement, "runtime_files", lambda: ())
    root = tmp_path.resolve()
    work = root / "work"
    frozen = work / "frozen"
    sub_rw = work / "sub"
    trial = root / "trial"
    locked = trial / "locked"
    for path in (frozen, sub_rw, locked):
        path.mkdir(parents=True)

    ro_under_rw = namespace_plan((work, sub_rw), (frozen,))
    assert [
        (item["source"], item["mode"])
        for item in ro_under_rw["mounts"]
        if str(root) in item["source"]
    ] == [(str(work), "rw"), (str(frozen), "ro")]

    rw_under_ro = namespace_plan((trial,), (root, locked))
    assert [
        (item["source"], item["mode"])
        for item in rw_under_ro["mounts"]
        if str(root) in item["source"]
    ] == [(str(root), "ro"), (str(trial), "rw"), (str(locked), "ro")]

    with pytest.raises(ConfinementUnavailable, match="conflicting mount modes"):
        namespace_plan((work,), (work,))
    with pytest.raises(ConfinementUnavailable, match="conflicting mount modes"):
        namespace_plan((work,), (), runtime=(work,))


def test_enter_namespace_mounts_parent_before_child_without_touching_existing_targets(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(confinement, "runtime_files", lambda: ())
    root = (tmp_path / "workspace").resolve()
    trial = root / "trial"
    trial.mkdir(parents=True)
    pinned = trial / "pinned.txt"
    pinned.write_text("frozen", encoding="utf-8")

    plan = namespace_plan((trial,), (root,), runtime=(pinned,))
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                **plan,
                "argv": ["/bin/true"],
                "cwd": str(trial),
                "result_marker": str(tmp_path / "marker.ran"),
            }
        ),
        encoding="utf-8",
    )

    jail = (tmp_path / "jail").resolve()
    jail.mkdir()
    mount_calls: list[list[str]] = []
    real_mkdir = Path.mkdir
    real_touch = Path.touch
    touched: list[Path] = []
    mkdirs: list[Path] = []

    def fake_run(argv, **kwargs):
        del kwargs
        if argv and argv[0] == "mount":
            mount_calls.append(list(argv))
            if argv[1:3] == ["--bind", str(root)]:
                target_trial = Path(argv[3]) / "trial"
                real_mkdir(target_trial, parents=True, exist_ok=True)
                real_touch(target_trial / "pinned.txt")
        return subprocess.CompletedProcess(argv, 0, "", "")

    def tracked_mkdir(self, *args, **kwargs):
        mkdirs.append(self)
        return real_mkdir(self, *args, **kwargs)

    def tracked_touch(self, *args, **kwargs):
        touched.append(self)
        return real_touch(self, *args, **kwargs)

    monkeypatch.setattr(confinement.subprocess, "run", fake_run)
    monkeypatch.setattr(confinement.tempfile, "mkdtemp", lambda prefix="": str(jail))
    monkeypatch.setattr(Path, "mkdir", tracked_mkdir)
    monkeypatch.setattr(Path, "touch", tracked_touch)
    monkeypatch.setattr(
        confinement.os, "chroot", lambda _jail: (_ for _ in ()).throw(RuntimeError("stop"))
    )

    with pytest.raises(RuntimeError, match="stop"):
        confinement.enter_namespace(str(config))

    relevant = [argv for argv in mount_calls if any(str(root) in part for part in argv)]
    assert [argv[:3] for argv in relevant] == [
        ["mount", "--bind", str(root)],
        ["mount", "-o", "remount,bind,ro"],
        ["mount", "--bind", str(trial)],
        ["mount", "--bind", str(pinned)],
        ["mount", "-o", "remount,bind,ro"],
    ]
    assert relevant[1][3].endswith(str(root))
    assert relevant[4][3].endswith(str(pinned))
    assert not any(path.name == "trial" for path in mkdirs)
    assert not any(path.name == "pinned.txt" for path in touched)


def test_runtime_roots_have_no_ancestor_descendant_overlap():
    roots = runtime_roots()
    for i, first in enumerate(roots):
        for j, second in enumerate(roots):
            if i != j:
                assert second not in first.parents


def test_runtime_roots_collapses_base_descendants_with_sibling_venv(tmp_path, monkeypatch):
    import sysconfig

    base = (tmp_path / "python-base").resolve()
    venv = (tmp_path / "venv").resolve()
    stdlib = base / "lib" / "python3.11"
    bindir = base / "bin"
    venv_bin = venv / "bin"
    for directory in (stdlib, bindir, venv_bin):
        directory.mkdir(parents=True)
    executable = bindir / "python3"
    executable.write_text("", encoding="utf-8")

    monkeypatch.setattr(confinement.sys, "prefix", str(venv))
    monkeypatch.setattr(confinement.sys, "base_prefix", str(base))
    monkeypatch.setattr(confinement.sys, "executable", str(executable))
    monkeypatch.setattr(
        sysconfig,
        "get_path",
        lambda name, *args, **kwargs: str(stdlib) if name == "stdlib" else "",
    )

    roots = runtime_roots()
    assert roots == (base, venv)
    _assert_runtime_roots_exclude_broad_hosts(roots, prefix=venv, base_prefix=base, stdlib=stdlib)


def test_contained_venv_under_base_prefix_checks_conflicts_and_visibility(tmp_path, monkeypatch):
    import sysconfig

    base = (tmp_path / "python-base").resolve()
    venv = base / "venv"
    stdlib = base / "lib" / "python3.11"
    bindir = base / "bin"
    outside_work = (tmp_path / "outside-work").resolve()
    nested_work = base / "work"
    nested_venv = nested_work / "venv"
    for directory in (stdlib, bindir, venv / "bin", outside_work, nested_venv / "bin"):
        directory.mkdir(parents=True)
    executable = bindir / "python3"
    executable.write_text("", encoding="utf-8")

    monkeypatch.setattr(confinement.sys, "prefix", str(venv))
    monkeypatch.setattr(confinement.sys, "base_prefix", str(base))
    monkeypatch.setattr(confinement.sys, "executable", str(executable))
    monkeypatch.setattr(
        sysconfig,
        "get_path",
        lambda name, *args, **kwargs: str(stdlib) if name == "stdlib" else "",
    )
    monkeypatch.setattr(confinement, "runtime_files", lambda: ())

    roots = runtime_roots()
    assert roots == (base,)
    _assert_runtime_roots_exclude_broad_hosts(roots, prefix=venv, base_prefix=base, stdlib=stdlib)

    for runtime_path in (base, venv, stdlib, bindir):
        with pytest.raises(ConfinementUnavailable, match="conflicting mount modes"):
            namespace_plan((runtime_path,), ())

    plan = namespace_plan((outside_work,), ())
    assert [(item["source"], item["mode"]) for item in plan["mounts"]] == [
        (str(outside_work), "rw"),
        (str(base), "ro"),
    ]

    monkeypatch.setattr(confinement.sys, "prefix", str(nested_venv))
    nested_roots = runtime_roots()
    assert nested_roots == (base,)
    _assert_runtime_roots_exclude_broad_hosts(
        nested_roots, prefix=nested_venv, base_prefix=base, stdlib=stdlib
    )
    nested_plan = namespace_plan((nested_work,), ())
    assert [(item["source"], item["mode"]) for item in nested_plan["mounts"]] == [
        (str(base), "ro"),
        (str(nested_work), "rw"),
        (str(nested_venv), "ro"),
    ]


@pytest.mark.skipif(not namespaces_available(), reason="user namespaces are unavailable")
def test_unshare_enforces_nested_ro_under_rw_and_rw_under_ro(tmp_path):
    work = tmp_path / "work"
    frozen = work / "frozen"
    frozen.mkdir(parents=True)
    (frozen / "seed.txt").write_text("frozen-seed", encoding="utf-8")
    script_ro_under_rw = (
        "import errno\n"
        "from pathlib import Path\n"
        f"assert Path({str(frozen / 'seed.txt')!r}).read_text(encoding='utf-8') == 'frozen-seed'\n"
        f"Path({str(work / 'ok.txt')!r}).write_text('ok', encoding='utf-8')\n"
        "try:\n"
        f"    Path({str(frozen / 'blocked.txt')!r}).write_text('no', encoding='utf-8')\n"
        "except OSError as exc:\n"
        "    assert exc.errno == errno.EROFS, exc\n"
        "else:\n"
        "    raise AssertionError('nested read-only mount was writable')\n"
    )
    first = UnshareBackend().run(
        (sys.executable, "-c", script_ro_under_rw),
        work,
        (work,),
        (frozen,),
        time.monotonic() + 30,
    )
    assert first["status"] == "completed", first
    assert (work / "ok.txt").read_text(encoding="utf-8") == "ok"
    assert not (frozen / "blocked.txt").exists()

    root = tmp_path / "root"
    trial = root / "trial"
    trial.mkdir(parents=True)
    (root / "seed.txt").write_text("root-seed", encoding="utf-8")
    script_rw_under_ro = (
        "import errno\n"
        "from pathlib import Path\n"
        f"assert Path({str(root / 'seed.txt')!r}).read_text(encoding='utf-8') == 'root-seed'\n"
        f"Path({str(trial / 'ok.txt')!r}).write_text('ok', encoding='utf-8')\n"
        "try:\n"
        f"    Path({str(root / 'blocked.txt')!r}).write_text('no', encoding='utf-8')\n"
        "except OSError as exc:\n"
        "    assert exc.errno == errno.EROFS, exc\n"
        "else:\n"
        "    raise AssertionError('read-only parent mount was writable')\n"
    )
    second = UnshareBackend().run(
        (sys.executable, "-c", script_rw_under_ro),
        trial,
        (trial,),
        (root,),
        time.monotonic() + 30,
    )
    assert second["status"] == "completed", second
    assert (trial / "ok.txt").read_text(encoding="utf-8") == "ok"
    assert not (root / "blocked.txt").exists()


def test_unshare_conflicting_mount_modes_fails_before_spawning_candidate(tmp_path, monkeypatch):
    monkeypatch.setattr(confinement, "runtime_files", lambda: ())
    work = (tmp_path / "work").resolve()
    work.mkdir()
    marker = work / "ran.txt"
    spawned = []

    def unexpected_popen(*args, **kwargs):
        spawned.append((args, kwargs))
        raise AssertionError("unshare should not spawn on conflicting mount modes")

    monkeypatch.setattr(confinement.subprocess, "Popen", unexpected_popen)
    script = (
        f"from pathlib import Path; Path({str(marker)!r}).write_text('ran', encoding='utf-8')"
    )
    with pytest.raises(ConfinementUnavailable, match="conflicting mount modes"):
        UnshareBackend().run(
            (sys.executable, "-c", script),
            work,
            (work,),
            (work,),
            time.monotonic() + 30,
        )
    assert spawned == []
    assert not marker.exists()


def test_enter_namespace_mount_failure_exits_before_arming_or_exec(tmp_path, monkeypatch):
    monkeypatch.setattr(confinement, "runtime_files", lambda: ())
    root = (tmp_path / "workspace").resolve()
    frozen = root / "frozen"
    frozen.mkdir(parents=True)
    marker = tmp_path / "marker.ran"
    plan = namespace_plan((root,), (frozen,))
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                **plan,
                "argv": ["/bin/true"],
                "cwd": str(root),
                "result_marker": str(marker),
            }
        ),
        encoding="utf-8",
    )

    jail = (tmp_path / "jail").resolve()
    jail.mkdir()
    frozen_target = str(jail.joinpath(*frozen.parts[1:]))
    exec_calls: list[tuple] = []

    def fake_run(argv, **kwargs):
        del kwargs
        if argv == ["mount", "-o", "remount,bind,ro", frozen_target]:
            return subprocess.CompletedProcess(argv, 1, "", "remount ro denied")
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(confinement.subprocess, "run", fake_run)
    monkeypatch.setattr(confinement.tempfile, "mkdtemp", lambda prefix="": str(jail))
    monkeypatch.setattr(
        confinement.os,
        "chroot",
        lambda _jail: (_ for _ in ()).throw(AssertionError("chroot reached after mount failure")),
    )
    monkeypatch.setattr(confinement.os, "execvpe", lambda *args: exec_calls.append(args))

    with pytest.raises(SystemExit, match="remount ro denied"):
        confinement.enter_namespace(str(config))

    assert exec_calls == []
    assert not marker.exists()


@pytest.mark.skipif(not namespaces_available(), reason="user namespaces are unavailable")
def test_unshare_mount_init_failure_does_not_execute_candidate(tmp_path):
    work = (tmp_path / "work").resolve()
    work.mkdir()
    missing = (tmp_path / "missing").resolve()
    marker = work / "ran.txt"
    script = (
        f"from pathlib import Path; Path({str(marker)!r}).write_text('ran', encoding='utf-8')"
    )
    with pytest.raises(ConfinementUnavailable):
        UnshareBackend().run(
            (sys.executable, "-c", script),
            work,
            (work,),
            (missing,),
            time.monotonic() + 30,
        )
    assert not marker.exists()
