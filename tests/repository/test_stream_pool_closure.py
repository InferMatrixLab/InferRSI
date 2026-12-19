"""Guard the native session runtime against dependencies on the optional CPU fixture.

Synthetic contract data, not a hardware result.
The baseline was collected by running the pinned main commit's own source_files
on its archived src/inferrsi tree. Refresh it only from a reviewed upstream tree.
"""

import ast
import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from inferrsi.harness.manager import _runtime

PACKAGE = Path(__file__).resolve().parents[2] / "src/inferrsi"
BASELINE = Path(__file__).with_name("stream_pool_runtime_baseline.json")


def _manifest(package):
    """Use the supplied package root for both dependency resolution and content hashing."""
    return {
        name: hashlib.sha256((package / name).read_bytes()).hexdigest()
        for name in _runtime.source_files(package)
    }


def _digest(files):
    serialized = json.dumps(files, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _assert_isolated(files):
    assert files
    # Session identity walks manager/__init__.py, so optional offline packages
    # must stay off that initializer. stream_pool and continuous_lane are both
    # outside managed-session execution.
    imports = [
        name for name in files
        if {"stream_pool", "continuous_lane", "_continuous_lane"}
        & set(name.removesuffix(".py").split("/"))
    ]
    assert not imports, imports
    baseline = json.loads(BASELINE.read_bytes())
    assert re.fullmatch(r"[0-9a-f]{40}", baseline["main_commit"])
    assert files == baseline["files"], baseline["main_commit"]
    assert _digest(files) == baseline["sha256"]


def test_session_closure_matches_pinned_main():
    _assert_isolated(_manifest(PACKAGE))


def test_integrations_initializer_remains_import_free():
    tree = ast.parse((PACKAGE / "apps/integrations/__init__.py").read_bytes())
    assert not any(isinstance(node, (ast.Import, ast.ImportFrom)) for node in ast.walk(tree))


def test_session_root_import_adds_stream_pool_to_closure(tmp_path):
    """Distinguish discovery of the new dependency from a change to the importer alone."""
    package = tmp_path / "inferrsi"
    for name in _runtime.source_files(PACKAGE):
        target = package / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PACKAGE / name, target)

    added = "harness/manager/stream_pool/__init__.py"
    (package / added).parent.mkdir()
    (package / added).touch()
    clean = _manifest(package)
    _assert_isolated(clean)

    assert "inferrsi.harness.manager._session" in _runtime._ROOTS
    with (package / "harness/manager/_session.py").open("ab") as entry:
        entry.write(b"\nimport inferrsi.harness.manager.stream_pool\n")
    polluted = _manifest(package)
    assert polluted.keys() == clean.keys() | {added}
    assert _digest(polluted) != _digest(clean)
    with pytest.raises(AssertionError, match="stream_pool"):
        _assert_isolated(polluted)
