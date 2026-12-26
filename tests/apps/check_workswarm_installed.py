"""Replay the WorkSwarm backend lifecycle without model calls.

Run outside the checkout with --host-source and --archive in a disposable profile.
Use the host's prepared Python or pass this script's absolute path directly to
frozen WorkSwarm. The probe verifies the temporary roots before registry writes.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def check_cli_knowledge(invoke, generation):
    hit, = invoke("find", "performance-ceiling-analysis", "--kinds", "skill", "--limit", "1",
                  "--no-external", "--json")["items"]
    args = hit["read_args"].copy()
    item = invoke(*args)
    assert hit["id"] == "performance-ceiling-analysis"
    at = args.index("--revision") + 1
    assert item["revision"] == args[at]
    args[at] = "sha256:" + "0" * 64
    if generation:
        assert item["knowledge_generation"] == generation and item["status"] == "delivered"
        assert item["bodies"][0]["text"]
        stale = invoke(*args)
        assert stale["status"] == "unavailable_revision"
        assert stale["knowledge_generation"] == generation
        assert not stale.get("bodies") and "content" not in stale
    else:
        assert item["content"]
        material = invoke("read", item["ref"], "--revision", item["revision"], "--material")
        assert material["revision"] == item["revision"] and material["content"]
        invoke(*args, expected=2)


def _temporary_subroot(value, data: Path, label: str) -> Path:
    try:
        root = Path(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Unsupported WorkSwarm {label} root") from exc
    if not root.is_absolute():
        raise RuntimeError(f"WorkSwarm {label} root must be absolute")
    root = root.resolve()
    if data not in root.parents:
        raise RuntimeError(f"WorkSwarm {label} root must be under the temporary data root")
    return root


def _plugin_root(manager, data: Path) -> Path:
    try:
        user_root = Path(manager.get_user_workspace_dir())
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Unsupported WorkSwarm data root") from exc
    if not user_root.is_absolute() or user_root.resolve() != data:
        raise RuntimeError("WorkSwarm is not using the temporary data root")
    try:
        get_root = manager.get_local_root
    except AttributeError:  # v0.2.7; never fall back if the public call fails.
        get_root = getattr(manager, "_local_root", None)
    if not callable(get_root):
        raise RuntimeError("Unsupported WorkSwarm plugin root API")
    return _temporary_subroot(get_root("plugin_packages"), data, "plugin")


def _script_command(script: Path, *, isolated: bool = False) -> list[str]:
    if not script.is_absolute() or script.suffix != ".py" or not script.is_file():
        raise RuntimeError("Expected an absolute path to an existing .py script")
    if getattr(sys, "frozen", False):
        return [sys.executable, str(script)]
    flags = ["-I", "-S"] if isolated else []
    return [sys.executable, *flags, "-X", "utf8", str(script)]


def check(archive: Path, host_source: Path) -> dict:
    if not __debug__:
        raise RuntimeError("The install probe requires Python assertions")
    archive = archive.resolve()
    host_source = host_source.resolve()
    rendered_probe = Path(__file__).resolve().with_name("check_workswarm_rendered.py")
    # Resolve explicit inputs before changing cwd. Host imports can create logs.
    with tempfile.TemporaryDirectory(prefix="irsi-host-") as scratch:
        previous_cwd = Path.cwd()
        os.chdir(scratch)
        data = (Path(scratch) / "host-data").resolve()
        cache = Path(scratch) / "runtime-cache"
        assert not str(data).startswith("\\\\?\\")
        os.environ["JIUWENSWARM_DATA_DIR"] = str(data)
        runtime_env = dict(os.environ, LOCALAPPDATA=str(cache))
        sys.path.insert(0, str(host_source))
        sys.dont_write_bytecode = True
        try:
            from jiuwenswarm.common.utils import get_agent_sessions_dir
            from jiuwenswarm.server.runtime import extension_package_manager as manager
            from jiuwenswarm.server.runtime.session.session_metadata import (
                get_session_equipment,
                save_session_equipment,
            )

            # Check isolation before any native lifecycle mutation.
            plugin_root = _plugin_root(manager, data)
            _temporary_subroot(get_agent_sessions_dir(), data, "session")
            manager.upsert_plugin_marketplace_entry(
                "fixture-unrelated", installed=True, source="local",
            )
            sentinel = manager.read_plugin_marketplace_entries()
            workspace = Path(scratch) / "target with spaces"
            workspace.mkdir()
            evidence = workspace / "existing-evidence.txt"
            evidence.write_bytes(b"preserve existing evidence")
            (workspace / "inferrsi.py").write_text(
                "raise RuntimeError('target must not supply the runtime')\n", encoding="utf-8",
            )
            info = {}
            for cycle in range(2):
                assert manager.import_plugin_package({"path": str(archive)})["id"] == "inferrsi"
                card = next(c for c in manager.list_plugin_packages() if c["id"] == "inferrsi")
                assert not card["installed"] and not manager.is_plugin_allowed("inferrsi")
                manager.install_plugin_package({"id": "inferrsi"})
                assert manager.is_plugin_allowed("inferrsi")
                installed = manager.resolve_plugin_dir("inferrsi")
                assert installed.resolve() == plugin_root / "inferrsi"
                detail = manager.show_plugin_package("inferrsi")
                assert {"inferrsi", "inferrsi-feedback"} <= {s["id"] for s in detail["skills"]}
                save_session_equipment("fixture-empty", plugin_names=[])
                save_session_equipment("fixture-selected", plugin_names=["inferrsi"])
                assert get_session_equipment("fixture-empty", cache_bust=True)["plugin_names"] == []
                assert get_session_equipment(
                    "fixture-selected", cache_bust=True,
                )["plugin_names"] == ["inferrsi"]

                runtime = installed / "runtime"
                manifest = json.loads((runtime / "manifest.json").read_text(encoding="utf-8"))
                payload_bytes = (runtime / "payload.zip").read_bytes()
                assert hashlib.sha256(payload_bytes).hexdigest() == manifest["payload_sha256"]
                assert hashlib.sha256((runtime / "launcher.py").read_bytes()).hexdigest() == (
                    manifest["launcher_sha256"])
                with zipfile.ZipFile(io.BytesIO(payload_bytes)) as payload:
                    assert set(payload.namelist()) == set(manifest["files"])
                    for name, digest in manifest["files"].items():
                        assert hashlib.sha256(payload.read(name)).hexdigest() == digest
                    # Choose expectations from the verified archive, never from a failed lookup.
                    seal = "inferrsi/_atomic/knowledge/generation.json"
                    entry = "diffusers.cuda.diffusion.group_offload_transfer_overlap"
                    if seal in manifest["files"]:
                        generation = json.loads(payload.read(seal))["generation"]
                        assert generation.startswith("sha256:")
                        path = f"inferrsi/_atomic/knowledge/atoms/{entry}.original/record.json"
                    else:
                        generation = None
                        path = f"inferrsi/knowledge/data/skill_library/records/{entry}.json"
                    schema = json.loads(payload.read(path))["schema_version"]
                    assert generation or schema == 2
                rendered = Path(scratch) / f"rendered-{cycle}.json"
                handoff = subprocess.run(
                    [*_script_command(rendered_probe),
                     "--host-source", str(host_source), "--plugin", str(installed),
                     "--workspace", str(workspace), "--result", str(rendered),
                     "--record-schema", str(schema),
                     *(["--generation", generation] if generation else [])],
                    cwd=workspace, capture_output=True, text=True, encoding="utf-8", timeout=900,
                    env=runtime_env,
                )
                if handoff.returncode:
                    raise RuntimeError(
                        "Native model-facing handoff failed: " + handoff.stderr[-4000:]
                    )
                location = json.loads(rendered.read_text(encoding="utf-8"))
                assert location["success"] is True
                launcher = Path(location["launcher"])

                def invoke(*args: str, expected: int = 0):
                    result = subprocess.run(
                        [*_script_command(launcher, isolated=True), *args],
                        cwd=workspace, capture_output=True, text=True, encoding="utf-8",
                        timeout=180, env=runtime_env,
                    )
                    assert result.returncode == expected, (
                        "Installed CLI returned an unexpected code"
                    )
                    return json.loads(result.stdout) if expected == 0 else None

                info = invoke("--plugin-info")
                assert info["runtime"] == "bundled"
                assert info["content_sha256"] == manifest["content_sha256"]
                check_cli_knowledge(invoke, generation)
                manager.uninstall_plugin_package({"id": "inferrsi"})
                assert not installed.exists() and not manager.is_plugin_allowed("inferrsi")
                assert manager.read_plugin_marketplace_entries() == sentinel
                assert evidence.read_bytes() == b"preserve existing evidence"
            launcher_check = ("frozen WorkSwarm launcher" if getattr(sys, "frozen", False)
                              else "isolated launcher")
            return {
                "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                "runtime_version": info["runtime_version"],
                "content_sha256": info["content_sha256"],
                "completed_cycles": cycle + 1,
                "checks": ["import", "install", "card discovery", "selection metadata",
                           "ordinary host data root without extended-length prefix",
                           "installed file hashes", "model-rendered skill and locator handoff",
                           "native Find to pinned Read and partial Read continuation",
                           "native extension unload", launcher_check, "exact revision read",
                           "stale revision rejection", "uninstall", "reinstall",
                           "unrelated registry and evidence preserved"],
                "not_exercised": ["desktop UI", "LLM dispatch", "cancellation/reconnect"],
            }
        finally:
            # This is a disposable CLI process. Host imports open log files;
            # close them before TemporaryDirectory removes its Windows tree.
            logging.shutdown()
            os.chdir(previous_cwd)
            # The host root above is deliberately ordinary. Only our private
            # expanded cache needs extended paths during Windows scratch cleanup.
            if cache.exists() and os.name == "nt":
                assert cache.resolve().is_relative_to(Path(scratch).resolve())
                value = str(cache.resolve())
                shutil.rmtree("\\\\?\\UNC\\" + value[2:] if value.startswith("\\\\")
                              else "\\\\?\\" + value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-source", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.archive, args.host_source), indent=2))
