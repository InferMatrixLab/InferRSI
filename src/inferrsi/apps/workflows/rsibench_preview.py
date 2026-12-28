"""RSIBench-Infra routing and offline-only Harbor config compilation."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from inferrsi.benchmark.external import rsibench_infra as lite
from inferrsi.harness.executor.local_process import _supervise


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "--no-replace-objects", "--no-optional-locks", "-C", str(root),
         "-c", "core.fsmonitor=false", *args],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30,
        encoding="utf-8", env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
    ).stdout


def _inspect(root: Path) -> dict:
    report = {"suite": lite.SUITE, "upstream_revision": None, "pinned_revision": lite.REVISION,
              "revision_match": False, "tasks": []}
    try:
        if _git(root, "rev-parse", "--show-prefix").strip():
            return dict(report, error="Expected the suite checkout root")
        revision = _git(root, "rev-parse", "--verify", "HEAD").strip()
        report.update(upstream_revision=revision, revision_match=revision == lite.REVISION)
        if not report["revision_match"]:
            return dict(report, error="Unexpected suite revision")
        if _git(root, "status", "--porcelain", "--untracked-files=all"):
            return dict(report, error="Expected a clean suite checkout")
        report["tasks"] = lite.list_tasks(root)
    except (OSError, subprocess.SubprocessError, ValueError):
        return dict(report, error="Cannot verify RSIBench-Infra checkout and task contracts")
    return report


def _validate(args) -> None:
    live = getattr(args, "live", False)
    for key in (
        "executor", "gpus", "reasoning_effort", "agent_auth", "proot", "python", "python_env",
        "runner_arg", "candidate_patch", "agent_command", "agent_env", "inferrsi_plugin",
        "oracle_tolerance",
    ):
        if live and key == "inferrsi_plugin":
            continue
        if getattr(args, key, None) is not None:
            raise ValueError(f"RSIBench-Infra does not support --{key.replace('_', '-')}")
    if args.external_action == "list" and not live:
        return
    if args.external_action != "run" or live == getattr(args, "print_config", False):
        raise ValueError("RSIBench-Infra run requires exactly one of --print-config or --live")
    if args.task not in lite.TASKS:
        raise ValueError("Unknown RSIBench-Infra Lite task")
    if live:
        if (args.mode != "agent" or args.agent != "codex" or not args.inferrsi_plugin
                or not re.fullmatch(r"(?:openai/)?[A-Za-z0-9][A-Za-z0-9_.-]*", args.model or "")):
            raise ValueError("--live requires agent mode, codex, a model ID and --inferrsi-plugin")
    elif args.mode == "oracle":
        if args.agent is not None or args.model is not None:
            raise ValueError("Oracle does not accept --agent or --model")
    elif args.mode == "agent":
        if (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.agent or "")
                or args.agent == "oracle"
                or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_./:-]*", args.model or "")):
            raise ValueError("Agent preview requires a non-oracle --agent and a model ID")
    else:
        raise ValueError("RSIBench-Infra supports only oracle and agent previews")


def _compile(root: Path, work: Path, args) -> None:
    """Compile outside the checkout. Never export the raw config or any generated snapshot."""
    if sys.platform != "linux":
        raise ValueError("RSIBench-Infra preview requires Linux network namespaces")
    checkout = work / "suite"
    # Copy only versioned inputs, never the user's .env, previous runs or generated files.
    for name in _git(root, "ls-files", "-z").split("\0"):
        if not name:
            continue
        source = root / name
        if source.resolve() != source or not source.is_file():
            raise ValueError("Invalid RSIBench-Infra source file")
        target = checkout / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    home = work / "home"
    home.mkdir()
    binaries = root / ".venv/bin"
    env = {
        "HOME": str(home), "TMPDIR": str(work), "LANG": "C.UTF-8",
        "PATH": f"{binaries}:/usr/bin:/bin",
        "HARBOR_BIN": str(binaries / "harbor"), "PYTHON_BIN": str(binaries / "python3"),
    }
    argv = [
        "/usr/bin/unshare", "--user", "--map-root-user", "--net", "--",
        "/bin/bash", "scripts/run/run_task.sh", "--config", lite.PRESET,
        "--path", f"tasks/{args.task}", "--print-config",
        "--agent", args.agent if args.mode == "agent" else "oracle",
    ]
    if args.mode == "agent":
        argv.extend(["--model", args.model])
    stdout = work / "config.json"
    run = _supervise(argv, checkout, env, stdout, work / "stderr", time.monotonic() + 120)
    if run["status"] != "completed" or run["returncode"] != 0 or not run["domain_empty"]:
        raise ValueError("Isolated preview failed. Check the suite .venv and unshare support")
    config = json.loads(stdout.read_bytes())
    tasks = config["tasks"]
    # Harbor 0.21 omits default fields, including the default oracle.
    agent = {"name": "oracle"} if args.mode == "oracle" else {
        "name": args.agent, "model_name": args.model,
    }
    if (len(tasks) != 1 or Path(tasks[0]["path"]).name != args.task
            or config.get("agents", [{"name": "oracle"}]) != [agent]
            or config["verifier"]["kwargs"]["mode"] != "score"):
        raise ValueError("Preview did not resolve the requested configuration")


def command(args) -> tuple[dict, int]:
    _validate(args)
    root = Path(args.root).resolve()
    report = _inspect(root)
    if "error" in report:
        return report, 1
    if args.external_action == "list":
        return report, 0
    output = Path(args.output).resolve()
    if output.exists() or output.is_relative_to(root):
        raise ValueError("RSIBench-Infra requires a new output directory outside the suite")
    if getattr(args, "live", False):
        from .rsibench_live import run

        return run(args, root, output, report, _compile)
    try:
        with tempfile.TemporaryDirectory(prefix="rsibench-") as directory:
            _compile(root, Path(directory), args)
    except (OSError, KeyError, IndexError, TypeError, ValueError, subprocess.SubprocessError):
        return {"suite": lite.SUITE, "formal": False, "status": "runner_failed",
                "error": "Cannot verify isolated preview. Check Linux unshare and suite .venv"}, 1
    task = next(t for t in report.pop("tasks") if t["task"] == args.task)
    preview = {**report, **task, "mode": args.mode, "formal": False, "status": "preview"}
    output.mkdir(parents=True)
    (output / "preview.json").write_text(json.dumps(preview, indent=2) + "\n", encoding="utf-8")
    return preview, 0
