"""Process identity at the Git worker's launch gate."""

import json
import os
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from inferrsi.harness.evaluator import _static_check
from inferrsi.harness.executor import _git_worker
from inferrsi.harness.executor.candidates import identity, private_git_environment
from inferrsi.harness.manager import _round_worker
from inferrsi.harness.records.artifact_primitives import digest


@pytest.mark.parametrize("platform", ["nt", "posix"])
def test_scanner_rebuilds_the_private_git_environment(monkeypatch, tmp_path, platform):
    host = SimpleNamespace(name=platform, devnull=os.devnull, environ={
        "PATH": "tools", "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": "core.longpaths", "GIT_CONFIG_VALUE_0": "false",
        "GIT_CONFIG_KEY_1": "user.name", "GIT_CONFIG_VALUE_1": "other",
    })
    monkeypatch.setattr(_static_check.candidates, "os", host)
    monkeypatch.setattr(_static_check, "os", host)
    argv = ["scan", "a", "b", "c", "d", "v", "1", str(tmp_path)]
    monkeypatch.setattr(_static_check.sys, "argv", argv)
    monkeypatch.setattr(_git_worker, "await_launch", lambda *args: False)
    _static_check.main()

    expected = {
        "PATH": "tools", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_ATTR_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0",
    }
    if platform == "nt":
        expected.update(
            GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="core.longpaths", GIT_CONFIG_VALUE_0="true",
        )
    assert host.environ == expected

    def read_blob(args, *, env, stderr):
        assert env == expected
        return b"candidate"

    monkeypatch.setattr(subprocess, "check_output", read_blob)
    assert _static_check._read_candidate_blob(tmp_path, "candidate.py") == b"candidate"


def test_windows_redirector_bypass_requires_the_current_standard_venv(tmp_path, monkeypatch):
    prefix, base = tmp_path / "venv", tmp_path / "python.exe"
    executable = prefix / "Scripts" / "python.exe"
    executable.parent.mkdir(parents=True)
    executable.touch()
    runtime = SimpleNamespace(
        prefix=str(prefix), base_prefix=str(tmp_path), executable=str(executable),
        _base_executable=str(base),
    )
    host = SimpleNamespace(name="nt", path=os.path)
    monkeypatch.setattr(_git_worker, "sys", runtime)
    monkeypatch.setattr(_git_worker, "os", host)
    argv = [runtime.executable]
    base.touch()
    assert _git_worker._windows_venv_base(argv) is None
    (prefix / "pyvenv.cfg").touch()
    assert _git_worker._windows_venv_base(argv) == str(base)
    assert _git_worker._windows_venv_base(["git"]) is None
    host.name = "posix"
    assert _git_worker._windows_venv_base(argv) is None
    host.name = "nt"
    runtime._base_executable = runtime.executable
    assert _git_worker._windows_venv_base(argv) is None
    del runtime._base_executable
    assert _git_worker._windows_venv_base(argv) is None


def test_git_worker_records_the_interpreter_pid_and_argv(tmp_path, monkeypatch):
    probe = """
import json, os, sys
import pytest
print(json.dumps([os.getpid(), sys.orig_argv, sys.prefix, sys.executable, pytest.__file__]))
"""
    argv = [sys.executable, "-B", "-c", probe]
    if os.name == "nt" and sys.prefix != sys.base_prefix:
        monkeypatch.setenv("__PYVENV_LAUNCHER__", str(tmp_path / "stale.exe"))
    parent_launcher = os.environ.get("__PYVENV_LAUNCHER__")
    run = _git_worker.run(argv, _round_worker.child_directory(), tmp_path, time.time() + 10)
    assert run["status"] == "completed", (tmp_path / "stderr.log").read_bytes()
    launch = json.loads((tmp_path / "launch.json").read_bytes())
    pid, actual, prefix, executable, imported = json.loads((tmp_path / "result.txt").read_bytes())
    assert launch["pid"] == run["pid"] == pid
    assert launch["argv_sha256"] == digest(actual)
    assert launch["domain_empty"] is True
    assert (prefix, executable, imported) == (sys.prefix, sys.executable, pytest.__file__)
    assert os.environ.get("__PYVENV_LAUNCHER__") == parent_launcher
    assert argv[0] == sys.executable


def test_parent_pid_cannot_authorize_service_seal(tmp_path):
    source = tmp_path / "candidate.py"
    source.write_bytes(b"candidate\n")
    repo = tmp_path / "inputs"
    probe = """
import json, os, sys, time
from pathlib import Path
from inferrsi.harness.executor import _service_snapshot_git
record = {"state": "launched", "pid": os.getppid()}
(Path(sys.argv[1]).parent / "launch.json").write_text(json.dumps(record))
sys.argv.append(str(time.time() + 0.2))
_service_snapshot_git.main()
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", probe, str(repo), str(source), identity(source)],
        cwd=_round_worker.child_directory(), capture_output=True, check=True, timeout=10,
    )
    assert result.stdout == b""
    assert not repo.exists()


@pytest.mark.skipif(shutil.which("git") is None, reason="service sealing uses Git")
def test_service_seal_uses_the_registered_worker(tmp_path):
    source = tmp_path / "candidate.py"
    source.write_bytes(b"candidate\n")
    snapshot_id = identity(source)
    receipt = _round_worker._seal_service_candidate(
        tmp_path, {"candidate_name": source.name}, {"static_check": {"snapshot_id": snapshot_id}},
        time.time() + 10,
    )
    assert receipt is not None and receipt["snapshot_id"] == snapshot_id
    contents = subprocess.check_output(
        ["git", "-C", str(tmp_path / "source-git"), "show", f"{receipt['revision']}:candidate.py"],
        env=private_git_environment(),
    )
    assert contents == source.read_bytes()
    assert not list(tmp_path.glob(_git_worker.SEAL_PREFIX + "*"))
