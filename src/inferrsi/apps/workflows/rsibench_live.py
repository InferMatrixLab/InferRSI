"""Explicit, single-use dispatch to the supported Harbor runtime."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from inferrsi import __version__
from inferrsi.benchmark.external import rsibench_infra as lite
from inferrsi.benchmark.external import rsibench_trial as evidence
from inferrsi.harness.executor.local_process import _supervise

_REQUIRED = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "OPENAI_API_KEY",
             "GRM_JUDGE_BASE_URL", "GRM_JUDGE_API_KEY")
_OPTIONAL = ("OPENAI_BASE_URL", "REWARDKIT_JUDGE", "GRM_JUDGE_MODEL_METADATA")
_PLUGIN = ("plugin.json", "runtime/manifest.json", "runtime/launcher.py", "runtime/payload.zip",
           "skills/inferrsi/SKILL.md", "skills/inferrsi/scripts/inferrsi.py")
_BRIDGE = "inferrsi.apps.workflows.rsibench_harbor"


def plugin_hashes(plugin: Path) -> dict[str, str]:
    """Bind the exact files uploaded. A neighbouring file is never part of the transfer."""
    plugin = plugin.resolve()
    hashes = {name: evidence.digest(lite._file(plugin, name)) for name in _PLUGIN}
    manifest = lite._object(plugin, "runtime/manifest.json")
    metadata = lite._object(plugin, "plugin.json")
    if (metadata["name"] != "inferrsi" or manifest["host"] != "codex"
            or metadata["version"] != manifest["plugin_version"]
            or hashes["runtime/payload.zip"] != manifest["payload_sha256"]
            or hashes["runtime/launcher.py"] != manifest["launcher_sha256"]):
        raise ValueError("Invalid built InferRSI plugin")
    return hashes


def plugin_digest(plugin: Path) -> str:
    return hashlib.sha256(json.dumps(plugin_hashes(plugin), sort_keys=True).encode()).hexdigest()


def _probe_entry(root: Path, work: Path) -> None:
    """Exercise the exact staged task entry offline, before giving Harbor any credentials."""
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        directory = Path(tmp)
        binaries = root / ".venv/bin"
        launcher = work / "plugin/skills/inferrsi/scripts/inferrsi.py"
        argv = ["/usr/bin/unshare", "--user", "--map-root-user", "--net", "--",
                str(binaries / "python3"), "-B", str(launcher),
                "read", "--task", "task-performance"]
        cache = directory / "cache"
        cache.mkdir()
        env = {"HOME": tmp, "TMPDIR": str(cache), "LANG": "C.UTF-8",
               "PATH": f"{binaries}:/usr/bin:/bin"}
        output = directory / "read.json"
        run = _supervise(argv, directory, env, output, directory / "stderr", time.monotonic() + 120)
        if run["status"] != "completed" or run["returncode"] != 0 or not run["domain_empty"]:
            raise ValueError("Plugin task entry failed")
        response = lite._object(directory, "read.json")
        if response.get("name") != "task-performance" or not response.get("instructions"):
            raise ValueError("The plugin cannot load task-performance")


def _approval(args, plugin: Path) -> tuple[Path, dict]:
    """The authorized runner provisions one non-secret grant per approved request."""
    path = os.environ.get("INFERRSI_RSIBENCH_APPROVAL")
    if not path:
        raise ValueError("--live needs a separate one-use runner approval")
    grant = Path(path)
    try:
        if not grant.is_absolute() or grant.resolve() != grant or not grant.is_file():
            raise ValueError
        approval = json.loads(grant.read_bytes())
        seconds = approval["timeout_sec"]
        if (not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+/issues/\d+#issuecomment-\d+",
                             approval["decision"])
                or approval["task"] != args.task or approval["model"] != args.model
                or approval["plugin_sha256"] != plugin_digest(plugin)
                or approval["upstream_revision"] != lite.REVISION
                or type(seconds) is not int or seconds <= 0
                or approval["inputs_and_budget_verified"] is not True):
            raise ValueError
    except (KeyError, TypeError, ValueError, OSError):
        raise ValueError("Check the runner approval, selected task and built plugin") from None
    if not all(os.environ.get(key) for key in _REQUIRED):
        raise ValueError("The approved runner needs distinct Modal, Agent and GRM settings")
    if os.environ["OPENAI_API_KEY"] == os.environ["GRM_JUDGE_API_KEY"]:
        raise ValueError("Separate Agent and judge credentials are required")
    return grant, approval


def successful_entry(stdout: str) -> dict | None:
    """Select a completed Codex exec event, never an assistant message or shell snippet."""
    session = None
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
            if event["type"] == "thread.started":
                session = event["thread_id"]
            if event["type"] != "item.completed" or not session:
                continue
            item = event["item"]
            if (item["type"] != "command_execution" or item["status"] != "completed"
                    or item["exit_code"] != 0):
                continue
            argv = shlex.split(item["command"])
            if len(argv) == 3 and argv[0] in ("/bin/bash", "/bin/sh", "bash", "sh") \
                    and argv[1] in ("-c", "-lc"):
                argv = shlex.split(argv[2])
            if argv == evidence.ENTRY.split():
                return {"session_id": session, "event_id": item["id"], "exit_code": 0}
        except (TypeError, KeyError, ValueError):
            continue
    return None


def _dispatch(root: Path, work: Path, timeout: int, marker: Path) -> dict:
    binaries = root / ".venv/bin"
    deadline = time.monotonic() + timeout
    env = {k: os.environ[k] for k in (*_REQUIRED, *_OPTIONAL) if k in os.environ}
    env.update(
        HOME=str(work / "home"), TMPDIR=str(work), LANG="C.UTF-8",
        INFERRSI_RSIBENCH_CLAIM=str(marker),
        INFERRSI_RSIBENCH_DEADLINE=str(deadline),
        PATH=f"{binaries}:/usr/bin:/bin", HARBOR_TELEMETRY="0", PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join((str(work / "suite"), str(Path(__file__).resolve().parents[3]))),
    )
    # The child uses Harbor's own dependencies. Raw console output may include service details.
    return _supervise([str(binaries / "python3"), "-m", _BRIDGE], work, env,
                      Path(os.devnull), Path(os.devnull), deadline)


def run(args, root: Path, output: Path, report: dict, compile_config) -> tuple[dict, int]:
    plugin = Path(args.inferrsi_plugin).resolve()
    if sys.platform != "linux" or output.is_relative_to(plugin) or any(
            (p / ".git").exists() for p in output.parents):
        raise ValueError("--live needs Linux and private output outside repositories and plugins")
    grant, approval = _approval(args, plugin)
    marker = grant.with_name(grant.name + ".claimed")
    if marker.exists():
        raise ValueError("Request already claimed. Inspect the original job before retrying")
    output.mkdir(mode=0o700, parents=True)
    work = output / "private"
    work.mkdir(mode=0o700)
    request = {"suite": lite.SUITE, "task": args.task, "model": args.model, "formal": False,
               "request_id": str(uuid4()), "inferrsi_version": __version__, "checkout_clean": True,
               "upstream_revision": lite.REVISION, "decision": approval["decision"],
               "plugin_sha256": approval["plugin_sha256"], "timeout_sec": approval["timeout_sec"],
               "resources": next(t["effective_resources"] for t in report["tasks"]
                                 if t["task"] == args.task)}
    try:
        for name in _PLUGIN:
            target = work / "plugin" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(lite._file(plugin, name), target)
        if plugin_digest(work / "plugin") != request["plugin_sha256"]:
            raise ValueError("Staged plugin changed")
        compile_config(root, work, args)
        _probe_entry(root, work)
    except (OSError, KeyError, TypeError, ValueError, IndexError):
        raise ValueError("Preflight failed. Check the suite and plugin task entry") from None
    # Claim only after offline validation. Never release on an unknown dispatch outcome.
    (work / "request.json").write_text(json.dumps(request), encoding="utf-8")
    try:
        with marker.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(request))
    except FileExistsError:
        raise ValueError("Request already claimed") from None
    execution = _dispatch(root, work, request["timeout_sec"], marker)
    result = {"suite": lite.SUITE, "task": args.task, "formal": False, "status": "runner_failed",
              "request_id": request["request_id"], "cloud_cleanup": "check_provider",
              "evidence_complete": False, "runner_status": execution["status"],
              "returncode": execution["returncode"], "local_cleanup": execution["domain_empty"]}
    if execution["status"] == "completed" and execution["returncode"] == 0 \
            and execution["domain_empty"]:
        try:
            receipt = lite._object(work, "receipt.json")
            result.update(evidence.inspect_run(work, request, receipt))
        except (ValueError, OSError, TypeError, KeyError):
            result["status"] = "invalid_result"
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result, 0 if result["evidence_complete"] else 1
