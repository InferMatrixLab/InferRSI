"""Capture OmniServer output in the isolated upstream pytest process."""

import os
import re
import subprocess
from pathlib import Path

import pytest


def _memory_snapshot():
    # Keep only chip memory counters. The process table includes other users' commands.
    result = subprocess.run(
        ["npu-smi", "info"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, errors="replace", check=True, timeout=5,
    )
    rows = []
    device = None
    for line in result.stdout.splitlines():
        if "process" in line.lower():
            break
        cells = line.strip().strip("|").split("|")
        if len(cells) != 3:
            continue
        if ":" not in cells[1]:
            device = re.match(r"\s*(\d+)\s+\S+", cells[0])
            continue
        usage = re.findall(r"(\d+)\s*/\s*(\d+)", cells[2])
        if usage:
            used, total = usage[-1]
            label = f"device {device[1]}" if device else "device"
            rows.append(f"{label} memory at failure (MB) used={used} total={total}")
    return rows


def _cann_errors():
    # This directory is private to one scenario, never the host's shared log tree.
    root = Path(os.environ["ASCEND_PROCESS_LOG_PATH"])
    if root.is_symlink() or not root.is_dir():
        return []
    errors = []
    for path in sorted(root.rglob("*.log"))[:32]:
        if not path.is_file() or path.resolve() != path.absolute() or path.stat().st_nlink != 1:
            continue
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 256 * 1024))
            for line in stream:
                if re.search(rb"\b(ERROR|FATAL|ERR\d{4,})\b", line, re.I):
                    errors.append(line[:2048].decode("utf-8", errors="replace").rstrip())
                    if len(errors) >= 200:
                        return errors
    return errors


def _logged_server(base, log):
    class LoggedServer(base):
        def _record_server_stderr_line(self, line):
            # Keep upstream's port retry, marker capture and bounded exception tail.
            super()._record_server_stderr_line(line)
            try:
                log.write(line)
            except (OSError, ValueError):
                pass  # Never stop draining the worker pipe.

        def __enter__(self):
            try:
                return super().__enter__()
            except Exception:
                for label, collect in (("npu-smi", _memory_snapshot), ("CANN", _cann_errors)):
                    try:
                        rows = collect() or ["no records available"]
                    except Exception as error:
                        # Missing Ascend tools or unreadable logs must not mask the worker failure.
                        rows = [f"unavailable ({type(error).__name__})"]
                    try:
                        for row in rows:
                            log.write(f"[startup failure][{label}] {row}\n")
                    except (OSError, ValueError):
                        break
                raise

    return LoggedServer


def pytest_collection_modifyitems(config, items):
    """Install before upstream setup creates the service, including cached fixtures."""
    modules = {item.module for item in items
               if hasattr(getattr(item, "module", None), "OmniServer")}
    if not modules:
        if items:
            print("[omni-server] No OmniServer binding found in the upstream runner", flush=True)
        return
    path = Path(os.environ["INFERRSI_OMNI_RECEIPTS"]) / "server.log"
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_EXCL, 0o600)
    log = os.fdopen(fd, "a", encoding="utf-8", buffering=1)
    config.add_cleanup(log.close)
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    patch.setenv("INFERRSI_CAPTURE_SERVER_STDOUT", "1")
    for module in modules:
        patch.setattr(module, "OmniServer", _logged_server(module.OmniServer, log))
