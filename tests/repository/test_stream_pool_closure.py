"""Guard the native session runtime against optional offline modules.

Synthetic contract data, not a hardware result.
The managed-session import closure may change as core files evolve. It must
stay non-empty, resolve every session root, and never include stream_pool,
continuous_lane, or _continuous_lane.
"""

import ast
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from inferrsi.harness.manager import _runtime

PACKAGE = Path(__file__).resolve().parents[2] / "src/inferrsi"
_OFFLINE = frozenset({"stream_pool", "continuous_lane", "_continuous_lane"})
_SESSION = "harness/manager/_session.py"


def _manifest(package):
    """Use the supplied package root for both dependency resolution and content hashing."""
    return {
        name: hashlib.sha256((package / name).read_bytes()).hexdigest()
        for name in _runtime.source_files(package)
    }


def _digest(files):
    serialized = json.dumps(files, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _offline_imports(files):
    return [
        name
        for name in files
        if _OFFLINE & set(name.removesuffix(".py").split("/"))
    ]


def _unresolved_roots(files):
    present = set(files)
    missing = []
    for root in _runtime._ROOTS:
        parts = root.split(".")[1:]
        module = "/".join(parts) + ".py"
        package = "/".join((*parts, "__init__.py"))
        if module not in present and package not in present:
            missing.append(root)
    return missing


def _assert_isolated(files):
    assert files
    # Session identity walks the managed roots, so optional offline packages
    # must stay off that import closure.
    imports = _offline_imports(files)
    assert not imports, imports
    missing = _unresolved_roots(files)
    assert not missing, missing


def test_session_closure_excludes_optional_offline_modules():
    files = _manifest(PACKAGE)
    _assert_isolated(files)
    assert _runtime._ROOTS
    assert "inferrsi.harness.manager._session" in _runtime._ROOTS
    for name in (
        "harness/manager/stream_pool/__init__.py",
        "harness/continuous_lane/__init__.py",
        "harness/manager/_continuous_lane.py",
    ):
        polluted = {**files, name: "0" * 64}
        component = name.removesuffix(".py").rsplit("/", 1)[-1]
        with pytest.raises(AssertionError, match=component):
            _assert_isolated(polluted)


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

    session = package / _SESSION
    session.write_bytes(session.read_bytes() + b"\n_CLOSURE_EDIT = 1\n")
    edited = _manifest(package)
    _assert_isolated(edited)
    assert edited.keys() == clean.keys()
    assert edited[_SESSION] != clean[_SESSION]

    assert "inferrsi.harness.manager._session" in _runtime._ROOTS
    with session.open("ab") as entry:
        entry.write(b"\nimport inferrsi.harness.manager.stream_pool\n")
    polluted = _manifest(package)
    assert polluted.keys() == clean.keys() | {added}
    assert _digest(polluted) != _digest(clean)
    with pytest.raises(AssertionError, match="stream_pool"):
        _assert_isolated(polluted)
