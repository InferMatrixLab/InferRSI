"""Offline CLI contracts for repository tools used outside an installed package."""

import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO / "tools"


def invoke(cwd, *args, source_only=False):
    env = {**os.environ, "PYTHONUTF8": "1"}
    env.pop("PYTHONPATH", None)
    if source_only:
        env["PYTHONPATH"] = str(REPO / "src")
    return subprocess.run([sys.executable, *args], cwd=cwd, env=env, capture_output=True,
                          encoding="utf-8", timeout=30)


@pytest.mark.parametrize(("module", "flags"), [
    ("tools.run_store_reentry.check", ("--tlc-jar", "--output")),
    ("tools.plugins.build_dsh_plugin", ("--output",)),
])
def test_checkout_module_help_with_only_src_on_pythonpath(module, flags):
    result = invoke(REPO, "-m", module, "--help", source_only=True)
    assert result.returncode == 0, result.stderr
    for flag in flags:
        assert flag in result.stdout


@pytest.mark.parametrize("plugin", ["codex", "workswarm", "antigravity"])
def test_plugin_script_help_outside_checkout(tmp_path, plugin):
    result = invoke(tmp_path, TOOLS / "plugins" / f"build_{plugin}_plugin.py", "--help")
    assert result.returncode == 0, result.stderr
    assert "--output" in result.stdout and "--release-version" in result.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(("member", "status"), [
    ("pkg/src/inferrsi/__init__.py", 0),
    ("pkg/tools/unexpected.py", 1),
])
def test_release_check_is_standalone_and_read_only(tmp_path, member, status):
    # The release job can run this checker in isolation, without checkout imports.
    checker = shutil.copy2(TOOLS / "release/check_release.py", tmp_path)
    archive = tmp_path / "candidate.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        bundle.addfile(tarfile.TarInfo(member))
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    result = invoke(tmp_path, "-I", "-S", checker, "sdist", archive)
    assert result.returncode == status, result.stderr
    if status:
        assert "Source distribution includes repository-only material" in result.stderr
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
