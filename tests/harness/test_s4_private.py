"""The trusted client and local candidate may have the same Unix user."""

import os
import sys
import time
from pathlib import Path

import pytest

from inferrsi.harness.executor._private import command_prefix, require_isolation
from inferrsi.harness.executor.local_process import execute_command, supervised_service

_LINUX = sys.platform == "linux" and os.uname().machine in {"x86_64", "aarch64"}


def test_ordinary_launch_has_no_prefix_and_unsupported_host_fails_closed(monkeypatch):
    assert not command_prefix(None)
    assert not command_prefix({})
    monkeypatch.setattr(sys, "platform", "unsupported")
    with pytest.raises(OSError, match="Landlock"):
        command_prefix({"INFERRSI_S4_PRIVATE": "private"})


def test_matrix_requires_the_private_directory_and_launcher(tmp_path, monkeypatch):
    private = tmp_path / "private"
    private.mkdir()
    for env in ({}, {"INFERRSI_S4_PRIVATE": str(tmp_path)}):
        with pytest.raises(ValueError, match="isolation"):
            require_isolation(env, private)
    monkeypatch.setattr("inferrsi.harness.executor._private.command_prefix", lambda env: ())
    with pytest.raises(ValueError, match="isolation"):
        require_isolation({"INFERRSI_S4_PRIVATE": str(private)}, private)


@pytest.mark.skipif(not _LINUX, reason="Linux Landlock")
def test_same_user_cannot_read_current_or_previous_samples(tmp_path):
    private = tmp_path / ".private/s4"
    private.mkdir(parents=True)
    baseline = private / "baseline.json"
    baseline.write_text("private")
    workspace = tmp_path / "rounds/current"
    workspace.mkdir(parents=True)
    (workspace / "alias").symlink_to(baseline)
    probe = workspace / "probe.py"
    probe.write_text("""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import time

here = Path(__file__).parent
root = here.parents[1]
vault = root / ".private/s4"
assert "INFERRSI_S4_PRIVATE" not in os.environ
with tempfile.NamedTemporaryFile() as tmp:
    tmp.write(b"ok")
    tmp.flush()
    assert Path(tmp.name).read_bytes() == b"ok"
for target in (vault / "baseline.json", here / "alias"):
    try:
        target.read_text()
    except PermissionError:
        continue
    raise RuntimeError("private evidence was readable")
if len(sys.argv) > 1:
    (here / "ready").touch()
    while not (root / "rounds/next/command").exists():
        time.sleep(0.01)
    assert (root / "rounds/next/command").read_text() == "next"
    subprocess.run([sys.executable, __file__], check=True)
    try:
        (vault / "context.json").read_text()
    except PermissionError:
        (here / "verified").write_text(str(os.getpid()))
    else:
        raise RuntimeError("current context was readable")
""")
    env = dict(os.environ, INFERRSI_S4_PRIVATE=str(private), TMPDIR=str(tmp_path))
    argv = (sys.executable, str(probe))
    trial = execute_command(argv, workspace, tmp_path / "trial", time.monotonic() + 10,
                            environment=env)
    assert trial["status"] == "completed", Path(trial["stderr_path"]).read_text()
    with supervised_service(
        [*argv, "resident"], workspace, env, tmp_path / "service", {},
    ) as (process, owner):
        deadline = time.monotonic() + 10
        while not (workspace / "ready").exists():
            assert process.poll() is None and time.monotonic() < deadline
            time.sleep(0.01)
        (private / "context.json").write_text("private")
        next_round = tmp_path / "rounds/next"
        next_round.mkdir()
        (next_round / "command").write_text("next")
        assert process.wait(timeout=10) == 0, (tmp_path / "service/stderr.log").read_text()
        assert (workspace / "verified").read_text() == str(owner["pid"])
    assert owner["domain_empty"]
    assert baseline.read_text() == (private / "context.json").read_text() == "private"


@pytest.mark.skipif(not _LINUX, reason="Linux Landlock")
def test_zygote_cannot_read_samples_during_candidate_preload(tmp_path):
    from inferrsi.box.repos.vllm_ascend import (
        ZygoteCampaign,
        ZygoteCampaignConfig,
        ZygotePreloadPolicy,
    )

    private = tmp_path / ".private/s4"
    private.mkdir(parents=True)
    (private / "sample").write_text("private")
    source = tmp_path / "parent"
    source.mkdir()
    probe = source / "preload_probe.py"
    probe.write_text("""
from pathlib import Path

here = Path(__file__).parent
try:
    (here.parent / ".private/s4/sample").read_text()
except PermissionError:
    (here / "verified").touch()
""")
    env = dict(os.environ, INFERRSI_S4_PRIVATE=str(private))
    config = ZygoteCampaignConfig(
        campaign_dir=tmp_path / "zygote", device_id="npu-0",
        policy=ZygotePreloadPolicy(
            base_modules=("preload_probe",), excluded_prefixes=(), enable_forksafe_npu=False,
        ),
        parent_root=source, env=env, _isolation_prefix=command_prefix(env),
    )
    with ZygoteCampaign(config, hbm_probe=lambda devices: {str(d): 1.0 for d in devices}):
        assert (source / "verified").is_file()
