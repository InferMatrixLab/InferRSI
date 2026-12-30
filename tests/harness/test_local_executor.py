import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.harness.executor import local_process, process_group_empty


@pytest.mark.parametrize("error,expected", [(None, False), (ProcessLookupError, True),
                                            (PermissionError, None)])
def test_process_group_cleanup_receipt(monkeypatch, error, expected):
    def killpg(group, signal):
        assert (group, signal) == (81, 0)
        if error is not None:
            raise error()

    monkeypatch.setattr(local_process, "os", SimpleNamespace(killpg=killpg))
    monkeypatch.setattr(local_process, "_DRAIN_SECONDS", 0)
    assert process_group_empty(81) is expected


def test_process_group_cleanup_without_a_native_probe(monkeypatch):
    monkeypatch.setattr(local_process, "os", SimpleNamespace())
    assert process_group_empty(81) is None


def test_stop_tree_reports_eperm_for_an_exited_leader(monkeypatch):
    class Leader:
        pid = 4242

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    def deny(group, number):
        raise PermissionError(1, "Operation not permitted")

    if os.name != "nt":
        monkeypatch.setattr(os, "killpg", deny)
        monkeypatch.setattr(local_process, "_group_members", lambda group: None)
        assert local_process._stop_tree(Leader()) == (None, "EPERM")


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS zombie-only group EPERM")
def test_service_receipt_records_the_refused_stop_of_an_exited_leader(tmp_path):
    cmd = [sys.executable, "-c", "pass"]
    directory = tmp_path / "svc"
    with local_process.supervised_service(
        cmd, tmp_path, dict(os.environ), directory, {"kind": "darwin-zombie"},
    ) as (leader, receipt):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            state = subprocess.run(
                ["ps", "-o", "stat=", "-p", str(leader.pid)],
                capture_output=True, text=True, check=False,
            ).stdout.strip()
            if state.startswith("Z"):
                break
            time.sleep(0.02)
        else:
            pytest.fail("leader did not exit unreaped")
    stored = json.loads((directory / "owner.json").read_text())
    assert stored == receipt
    assert stored["termination_signal_refused"] == "EPERM"
    assert stored["domain_empty"] is True


@pytest.mark.skipif(os.name == "nt", reason="POSIX process group")
def test_service_receipt_records_refused_stop_and_the_empty_group(tmp_path, monkeypatch):
    calls = []

    def killpg(group, number):
        calls.append(number)
        if number == signal.SIGKILL:
            raise PermissionError(1, "Operation not permitted")
        raise ProcessLookupError(3, "No such process")

    monkeypatch.setattr(os, "killpg", killpg)
    directory = tmp_path / "svc"
    cmd = [sys.executable, "-c", "pass"]
    with local_process.supervised_service(
        cmd, tmp_path, dict(os.environ), directory, {"kind": "zombie-control"},
    ) as (process, receipt):
        process.wait(timeout=10)
    stored = json.loads((directory / "owner.json").read_text())
    assert stored == receipt
    assert stored["termination_signal_refused"] == "EPERM"
    assert stored["domain_empty"] is True
    assert signal.SIGKILL in calls and 0 in calls


@pytest.mark.skipif(os.name == "nt", reason="POSIX process group")
def test_service_receipt_keeps_a_denied_probe_unverified(tmp_path, monkeypatch):
    def deny(group, number):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "killpg", deny)
    directory = tmp_path / "svc"
    cmd = [sys.executable, "-c", "import time; time.sleep(30)"]
    with local_process.supervised_service(
        cmd, tmp_path, dict(os.environ), directory, {"kind": "denied-probe"},
        drain_seconds=0.2,
    ) as (_, receipt):
        assert receipt["pid"] is not None
    stored = json.loads((directory / "owner.json").read_text())
    assert stored["termination_signal_refused"] == "EPERM"
    assert stored["domain_empty"] is None


@pytest.mark.skipif(os.name == "nt", reason="POSIX process group")
def test_service_receipt_keeps_an_observable_group_unverified(tmp_path, monkeypatch):
    def killpg(group, number):
        if number == signal.SIGKILL:
            raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "killpg", killpg)
    monkeypatch.setattr(local_process, "_group_members", lambda group: {77: "S"})
    directory = tmp_path / "svc"
    cmd = [sys.executable, "-c", "import time; time.sleep(30)"]
    with local_process.supervised_service(
        cmd, tmp_path, dict(os.environ), directory, {"kind": "live-group"},
        drain_seconds=0.2,
    ) as (_, receipt):
        assert receipt["pid"] is not None
    stored = json.loads((directory / "owner.json").read_text())
    assert stored["termination_signal_refused"] == "EPERM"
    assert stored["domain_empty"] is False


def test_supervised_service_honors_custom_drain_seconds(tmp_path, monkeypatch):
    seen_wait_timeouts: list[float] = []
    seen_group_bounds: list[float | None] = []
    real_wait = subprocess.Popen.wait

    def record_wait(self, timeout=None):
        if timeout is not None:
            seen_wait_timeouts.append(timeout)
        return real_wait(self, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", record_wait)
    if os.name != "nt":
        real_group_empty = local_process._group_empty

        def record_group_empty(group, *, drain_seconds=None):
            seen_group_bounds.append(drain_seconds)
            return real_group_empty(group, drain_seconds=drain_seconds)

        monkeypatch.setattr(local_process, "_group_empty", record_group_empty)
    else:
        real_close = local_process._WindowsJob.close

        def record_close(self, *, drain_seconds=None):
            seen_group_bounds.append(drain_seconds)
            return real_close(self, drain_seconds=drain_seconds)

        monkeypatch.setattr(local_process._WindowsJob, "close", record_close)

    assert local_process._DRAIN_SECONDS == 10.0
    cmd = [sys.executable, "-c", "import time; time.sleep(30)"]
    with local_process.supervised_service(
        cmd,
        tmp_path,
        dict(os.environ),
        tmp_path / "svc",
        {"kind": "custom-drain-test"},
        drain_seconds=25.0,
    ) as (_, receipt):
        assert receipt["pid"] is not None
    assert receipt["domain_empty"] is True
    assert 25.0 in seen_wait_timeouts
    assert seen_group_bounds == [25.0]


@pytest.mark.parametrize(
    "bad_bound",
    [0, -1.0, True, "30", float("nan"), float("inf"), float("-inf"), 10**400],
)
def test_supervised_service_rejects_invalid_drain_seconds(tmp_path, bad_bound):
    svc_dir = tmp_path / "bad-svc"
    with pytest.raises(ValueError, match="drain_seconds"):
        with local_process.supervised_service(
            [sys.executable, "-c", "pass"],
            tmp_path,
            dict(os.environ),
            svc_dir,
            {"kind": "bad-drain"},
            drain_seconds=bad_bound,
        ):
            pass
    assert not svc_dir.exists()


def test_group_empty_bounded_by_finite_drain_seconds(monkeypatch):
    clock = [0.0]

    def fake_sleep(seconds):
        clock[0] += seconds

    monkeypatch.setattr(local_process, "os", SimpleNamespace(killpg=lambda group, sig: None))
    monkeypatch.setattr(local_process.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(local_process.time, "sleep", fake_sleep)
    assert local_process._group_empty(81, drain_seconds=1.0) is False
    assert clock[0] >= 1.0


def test_group_empty_accepts_a_group_whose_only_members_are_zombies(monkeypatch):
    monkeypatch.setattr(local_process, "os", SimpleNamespace(killpg=lambda group, sig: None))
    monkeypatch.setattr(local_process, "_DRAIN_SECONDS", 0)
    monkeypatch.setattr(local_process, "_group_members", lambda group: {77: "Z", 78: "Z"})
    assert local_process._group_empty(81) is True


def test_group_empty_keeps_a_group_that_still_holds_a_live_member(monkeypatch):
    monkeypatch.setattr(local_process, "os", SimpleNamespace(killpg=lambda group, sig: None))
    monkeypatch.setattr(local_process, "_DRAIN_SECONDS", 0)
    monkeypatch.setattr(local_process, "_group_members", lambda group: {77: "Z", 78: "S"})
    assert local_process._group_empty(81) is False


@pytest.mark.skipif(os.name == "nt", reason="POSIX process group state lives in /proc")
def test_group_members_reads_the_live_process_group():
    members = local_process._group_members(os.getpgrp())
    assert members is not None
    assert os.getpid() in members


def test_supervised_service_records_the_group_membership_it_observed(tmp_path):
    cmd = [sys.executable, "-c", "import time; time.sleep(30)"]
    with local_process.supervised_service(
        cmd, tmp_path, dict(os.environ), tmp_path / "svc", {"kind": "members-test"}
    ) as (_, receipt):
        assert receipt["pid"] is not None
    # The receipt keeps what the group still held once the kill landed, before this
    # process reaped the orphans it inherited, so a cleanup proof can be audited.
    if os.name == "nt":
        assert receipt["domain_members"] is None
    else:
        assert isinstance(receipt["domain_members"], dict)
    assert receipt["domain_empty"] is True


def test_local_executor_does_not_inherit_parent_stdin(tmp_path):
    child = tmp_path / "child.py"
    child.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "Path('received.txt').write_bytes(sys.stdin.buffer.read())\n",
        encoding="utf-8",
    )
    parent = tmp_path / "parent.py"
    parent.write_text(
        "import json\n"
        "import sys\n"
        "import time\n"
        "from pathlib import Path\n"
        "from inferrsi.harness.executor.local_process import execute_command\n"
        "command = (sys.executable, str(Path(__file__).with_name('child.py')))\n"
        "result = execute_command(command, Path.cwd(), Path('trial'), time.monotonic() + 30)\n"
        "print(json.dumps({'status': result['status']}))\n",
        encoding="utf-8",
    )
    environment = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2] / "src"))
    completed = subprocess.run(
        (sys.executable, str(parent)),
        cwd=tmp_path,
        env=environment,
        input="Unexpected instructions from the caller's input stream.\n",
        text=True,
        capture_output=True,
        check=True,
        timeout=60,
    )
    assert json.loads(completed.stdout) == {"status": "completed"}
    assert (tmp_path / "received.txt").read_bytes() == b""


def _zombie_state(pid):
    """Read one live /proc state letter, or None once the entry is gone."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return stat.rsplit(")", 1)[1].split()[0]


@pytest.mark.skipif(os.name == "nt", reason="POSIX zombies and /proc state live off Windows")
def test_reap_own_zombies_keeps_the_exit_status_of_a_tracked_child():
    """A second Popen-managed child in the group keeps its real returncode.

    ``waitpid`` on a zombie this process still holds a handle for consumes its
    exit status, and CPython's ``Popen._try_wait`` then reports ``returncode = 0``.
    """
    tracked = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(3)"])
    orphan = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(4)"])
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if _zombie_state(tracked.pid) == "Z" and _zombie_state(orphan.pid) == "Z":
            break
        time.sleep(0.01)
    assert _zombie_state(tracked.pid) == "Z"
    assert _zombie_state(orphan.pid) == "Z"

    members = {tracked.pid: "Z", orphan.pid: "Z"}
    local_process._reap_own_zombies(members, (tracked.pid,))

    # The tracked handle still reads the real exit status it waited for.
    assert tracked.wait(timeout=30) == 3
    # The untracked orphan this process inherited was reaped, so it left the group.
    assert _zombie_state(orphan.pid) is None
