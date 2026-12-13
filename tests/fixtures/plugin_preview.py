"""Compare actual installed launchers with the public CLI in an external workspace."""

import json
import os
import subprocess
import sys
from pathlib import Path

from tools.plugins.plugin_bundle import PROJECT


def assert_preview_contract(launcher: Path, manifest_path: Path, workspace: Path) -> None:
    assert (launcher.parent.parent / "references/task-preview.md").is_file()
    workspace.mkdir()
    (workspace / "inferrsi.py").write_text("raise AssertionError('workspace shadow')\n")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    environment = dict(os.environ, LOCALAPPDATA=str(workspace.parent / "runtime-cache"))
    bundled = [sys.executable, "-I", "-X", "utf8", str(launcher)]
    # Pin the source import ahead of cwd, just as the bundle pins its own runtime.
    direct = [sys.executable, "-X", "utf8", "-c",
              "import sys; sys.path.insert(0, sys.argv.pop(1)); "
              "from inferrsi.apps.cli import main; raise SystemExit(main())",
              str(PROJECT / "src")]

    def invoke(command, *args, raw=None, timeout=45):
        result = subprocess.run(
            [*command, *args], input=raw, cwd=workspace, capture_output=True,
            env=(environment if command is bundled else
                 dict(environment, PYTHONPATH=str(PROJECT / "src"))),
            timeout=timeout, check=False,
        )
        assert not result.stderr, result.stderr
        return result.returncode, json.loads(result.stdout)

    # The first WorkSwarm call expands and verifies the cache on a cold disk.
    status, discovery = invoke(bundled, "plugin", "capabilities", "--json", timeout=120)
    assert status == 0
    assert discovery["runtime_version"] == manifest["runtime_version"]
    assert discovery["content_sha256"] == manifest["content_sha256"]
    operation, = discovery["operations"]
    assert operation == {
        "id": "task.preview", "effect": "read_only", "available": True,
        "input_schema": "inferrsi.task.v1", "output_schema": "inferrsi.task-preview.v1",
        "reason_code": None,
    }
    fixtures = PROJECT / "tests/fixtures/task-input"
    inputs = [(name, (fixtures / name).read_bytes(), 0)
              for name in ("complete.yaml", "partial.yaml")]
    inputs.append(("invalid.yaml", b"schema_version: 1\nunknown_field: true\n", 1))
    for name, raw, expected_exit in inputs:
        task_file = workspace / name
        task_file.write_bytes(raw)
        before = {p.name: p.read_bytes() for p in workspace.iterdir()}
        expected = invoke(direct, "task", "preview", str(task_file), "--json")
        actual = invoke(bundled, "task", "preview", str(task_file), "--json")
        assert actual == expected and actual[0] == expected_exit
        inline = invoke(bundled, "task", "preview", "--stdin", "--base-dir",
                        str(workspace), "--json", raw=raw)
        assert inline == (expected_exit, dict(actual[1], task_file=None))
        assert actual[1]["execution"] == "not started"
        assert {p.name: p.read_bytes() for p in workspace.iterdir()} == before
