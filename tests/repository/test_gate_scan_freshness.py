"""Repeated isolation scans must observe source and policy changes in the same process."""

import os

import pytest

from tests.repository import _gate_policy_support as gate


def _write(root, relative, source):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return path


@pytest.fixture
def tree(tmp_path):
    for core in gate.CORE_NAMES:
        _write(tmp_path, f"{core}/__init__.py", "")
    return tmp_path


def test_same_size_and_mtime_source_change_refreshes_transitive_dynamic_imports(tree):
    _write(tree, "knowledge/entry.py", "from . import body\n")
    clean = "VALUE = 'json'".ljust(32) + "\n"
    changed = "__import__('json')".ljust(32) + "\n"
    path = _write(tree, "knowledge/body.py", clean)
    before = gate.first_wave_report(tree)
    assert before.isolation_complete
    stat = path.stat()
    path.write_text(changed, encoding="utf-8")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert path.stat().st_size == stat.st_size
    assert path.stat().st_mtime_ns == stat.st_mtime_ns
    after = gate.first_wave_report(tree)
    assert after.violations == (
        "inferrsi.knowledge.body reaches an undeclared dynamic import in inferrsi.knowledge.body",
        "inferrsi.knowledge.entry reaches an undeclared dynamic import in inferrsi.knowledge.body",
    )
    assert not after.isolation_complete
    path.write_text(clean, encoding="utf-8")
    assert gate.first_wave_report(tree) == before


def test_added_and_deleted_module_refreshes_relative_cycle_and_violation_paths(tree):
    _write(tree, "knowledge/a.py", "from . import b\n")
    _write(tree, "knowledge/b.py", "from . import a\n")
    before = gate.first_wave_report(tree)
    assert before.isolation_complete
    _write(tree, "knowledge/b.py", "from . import a, added\n")
    added = _write(tree, "knowledge/added.py", "from ..harness import engine\n")
    after = gate.first_wave_report(tree)
    assert "knowledge/added.py imports inferrsi.harness" in after.violations
    assert (
        "inferrsi.knowledge.a reaches inferrsi.harness: "
        "inferrsi.knowledge.a -> inferrsi.knowledge.b -> "
        "inferrsi.knowledge.added -> inferrsi.harness"
    ) in after.violations
    assert gate.first_wave_report(tree) == after
    added.unlink()
    _write(tree, "knowledge/b.py", "from . import a\n")
    assert gate.first_wave_report(tree) == before


def test_mutated_manifest_refreshes_exact_import_admission(tree):
    _write(tree, "benchmark/probe.py", "from inferrsi.harness.engine import VALUE\n")
    _write(tree, "harness/engine.py", "VALUE = 1\n")
    manifest = gate.load_manifest()
    before = gate.first_wave_report(tree, manifest)
    direct = "benchmark/probe.py imports inferrsi.harness"
    assert direct in before.violations
    manifest["compatibility_pairs"].append(
        {"importer": "benchmark.probe", "target": "inferrsi.harness.engine"}
    )
    after = gate.first_wave_report(tree, manifest)
    assert direct not in after.violations
    assert "allowlist: 1 compatibility pairs" in after.blockers
    # Direct admission never suppresses the forbidden transitive closure.
    assert any("inferrsi.benchmark.probe reaches inferrsi.harness" in v
               for v in after.violations)
    manifest["compatibility_pairs"].clear()
    assert gate.first_wave_report(tree, manifest) == before


def test_monkeypatched_dynamic_import_policy_is_scoped_to_each_report(tree, monkeypatch):
    _write(tree, "knowledge/body.py", "__import__('json')\n")
    before = gate.first_wave_report(tree)
    assert not before.isolation_complete
    with monkeypatch.context() as patch:
        patch.setattr(gate, "DYNAMIC_IMPORT_NAMES", frozenset())
        assert gate.first_wave_report(tree).isolation_complete
    assert gate.first_wave_report(tree) == before


def test_monkeypatched_entry_policy_is_scoped_to_each_report(tree, monkeypatch):
    _write(tree, "__main__.py", "from .apps.cli import main\n")
    before = gate.first_wave_report(tree)
    assert before.isolation_complete
    with monkeypatch.context() as patch:
        patch.setattr(gate, "MODULE_ENTRY_DELEGATION", ("inferrsi.apps.cli", "other"))
        assert "__main__.py imports inferrsi.apps" in gate.first_wave_report(tree).violations
    assert gate.first_wave_report(tree) == before


def test_adding_package_initializer_refreshes_bundle_load_exception(tree):
    _write(tree, "benchmark/tasks/sample/evaluate.py",
           "import importlib.util\nimportlib.util.module_from_spec(spec)\n")
    before = gate.first_wave_report(tree)
    assert before.isolation_complete
    assert before.runtime_execution == (
        "inferrsi.benchmark.tasks.sample.evaluate: "
        "importlib.util.module_from_spec executes files loaded by path in-process",
    )
    initializer = _write(tree, "benchmark/tasks/sample/__init__.py", "")
    after = gate.first_wave_report(tree)
    assert after.runtime_execution == ()
    assert after.violations == (
        "inferrsi.benchmark.tasks.sample.evaluate reaches an undeclared dynamic import "
        "in inferrsi.benchmark.tasks.sample.evaluate",
    )
    assert not after.isolation_complete
    initializer.unlink()
    assert gate.first_wave_report(tree) == before
