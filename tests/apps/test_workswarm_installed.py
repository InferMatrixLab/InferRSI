import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.apps import check_workswarm_installed as probe


def _data():
    return Path(os.environ["JIUWENSWARM_DATA_DIR"])


def _local(kind):
    assert kind == "plugin_packages"
    return _data() / kind / "local"


class RegistryWrite(Exception):
    pass


@pytest.fixture
def manager(monkeypatch):
    manager = SimpleNamespace(get_user_workspace_dir=_data,
                              upsert_plugin_marketplace_entry=Mock(side_effect=RegistryWrite))
    runtime = SimpleNamespace(extension_package_manager=manager)
    metadata = SimpleNamespace(get_session_equipment=None, save_session_equipment=None)
    utils = ModuleType("jiuwenswarm.common.utils")
    utils.get_agent_sessions_dir = lambda: _data() / "agent" / "sessions"
    monkeypatch.setitem(sys.modules, "jiuwenswarm.server.runtime", runtime)
    monkeypatch.setitem(
        sys.modules, "jiuwenswarm.server.runtime.session.session_metadata", metadata,
    )
    monkeypatch.setitem(sys.modules, "jiuwenswarm.common.utils", utils)
    # check() normally runs in a disposable process.
    monkeypatch.setenv("JIUWENSWARM_DATA_DIR", "")
    monkeypatch.setattr(probe, "sys", SimpleNamespace(path=[]))
    monkeypatch.setattr(probe, "logging", SimpleNamespace(shutdown=lambda: None))
    return manager


@pytest.mark.parametrize("apis", [
    {"_local_root": _local},
    {"_local_root": lambda kind: str(_local(kind))},
    {"get_local_root": _local},
    {"get_local_root": lambda kind: str(_local(kind))},
    {"get_user_workspace_dir": lambda: str(_data()), "get_local_root": _local},
    {"get_local_root": _local, "_local_root": pytest.fail},
])
def test_probe_accepts_known_plugin_roots(manager, tmp_path, apis):
    vars(manager).update(apis)
    with pytest.raises(RegistryWrite):
        probe.check(tmp_path / "plugin.zip", tmp_path)


@pytest.mark.parametrize("apis", [
    {},
    {"get_user_workspace_dir": lambda: _data().parent, "_local_root": _local},
    {"_local_root": lambda kind: _data() / ".." / kind},
    {"get_local_root": None, "_local_root": _local},
    {"get_local_root": lambda kind: _data() / ".." / kind, "_local_root": _local},
    {"get_local_root": lambda kind: _data(), "_local_root": _local},
    {"get_local_root": lambda kind: Path(kind), "_local_root": _local},
])
def test_probe_fails_before_registry_write(manager, tmp_path, apis):
    vars(manager).update(apis)
    with pytest.raises(RuntimeError, match="root"):
        probe.check(tmp_path / "plugin.zip", tmp_path)
    manager.upsert_plugin_marketplace_entry.assert_not_called()


def test_sessions_root_is_checked_before_registry_write(manager, tmp_path, monkeypatch):
    manager.get_local_root = _local
    monkeypatch.setattr(sys.modules["jiuwenswarm.common.utils"], "get_agent_sessions_dir",
                        lambda: _data().parent / "outside")
    with pytest.raises(RuntimeError, match="session root"):
        probe.check(tmp_path / "plugin.zip", tmp_path)
    manager.upsert_plugin_marketplace_entry.assert_not_called()


def test_public_root_error_does_not_trigger_legacy_fallback(manager, tmp_path):
    manager.get_local_root = Mock(side_effect=AttributeError("broken public root"))
    manager._local_root = _local
    with pytest.raises(AttributeError, match="broken public root"):
        probe.check(tmp_path / "plugin.zip", tmp_path)
    manager.upsert_plugin_marketplace_entry.assert_not_called()


@pytest.mark.parametrize("frozen", [False, True])
def test_host_and_isolated_launcher_commands(tmp_path, monkeypatch, frozen):
    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    script = tmp_path / "script with spaces.py"
    script.touch()
    utf8 = [] if frozen else ["-X", "utf8"]
    isolated = [] if frozen else ["-I", "-S", *utf8]
    assert probe._script_command(script) == [sys.executable, *utf8, str(script)]
    assert probe._script_command(script, isolated=True) == [sys.executable, *isolated, str(script)]
    with pytest.raises(RuntimeError, match="script"):
        probe._script_command(tmp_path / "missing.py")
