"""Run public-suite tasks (Φ-Bench first) and score them with the suite's own grader.

The flow is: task package -> land a change (a reference control, a candidate
patch or one agent command) -> capture the working-tree patch with the
package's ``pre_artifacts.sh`` -> run the package's grader -> judge the
``reward.json`` it writes. Benchmark (``inferrsi.benchmark.external``) owns
the task reading and the judgment; this module owns process execution.

Two executors:

- ``docker`` delegates the whole run to the suite's ``scripts/run_task.py``,
  which builds the task image and grades in a fresh offline container. This is
  the suite's reference path.
- ``rootless`` serves hosts without Docker or user namespaces. It recreates
  the image layout under one directory and maps it onto the container paths
  with ``proot``. It replays the Dockerfile's ``COPY`` and ``ENV``
  instructions, the one-commit baseline of ``/app/repo`` and the frozen
  ``/opt/verifier-baseline`` copies; it does not run other ``RUN`` steps
  (system or Python package installs). Supply a Python environment that has
  the task's dependencies with ``python_env``. Every result records
  ``fidelity`` and the Dockerfile steps it did not replay.

In agent mode the suite's ``tests/`` and ``solution/`` are staged only after the
agent has finished, mirroring the suite's mount-for-grading-only split; named
environment variables can be forwarded into that one step with ``agent_env``.
``inferrsi_plugin`` additionally puts a built InferRSI Codex plugin in that step's tree
and tells the agent to use InferRSI (rootless only): the plugin's standard
directory-plus-prompt use, so one run differs from its control only by InferRSI.
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # Python 3.10: declared in pyproject.toml.
    import tomli as tomllib

from inferrsi.benchmark.external import phibench
from inferrsi.harness.executor.local_process import _supervise

MODES = (*phibench.CONTROLS, "candidate", "agent")
EXECUTORS = ("rootless", "docker")
_BASE_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
_CONTROL_FLAG = {"oracle": "", "negative": "--negative", "noop": "--noop"}
# The suite runner caps a reference landing (its oracle agent) at 1800 s
# (scripts/run_task.py, the agent stage `timeout=... else 1800`).
_CONTROL_LANDING_TIMEOUT = 1800.0


# --------------------------------------------------------------------------- Dockerfile


def _logical_lines(text: str) -> list[str]:
    """Join continuations and drop heredoc bodies, which are RUN payloads."""
    lines, current, heredoc = [], "", None
    for raw in text.splitlines():
        if heredoc is not None:
            if raw.strip() == heredoc:
                heredoc = None
            continue
        stripped = raw.strip()
        if not current and (not stripped or stripped.startswith("#")):
            continue
        if current and stripped.startswith("#"):
            continue
        current += (" " if current else "") + stripped.rstrip("\\").strip()
        if stripped.endswith("\\"):
            continue
        marker = re.search(r"<<-?\s*'?\"?([A-Za-z_][A-Za-z0-9_]*)'?\"?", current)
        if marker:
            heredoc = marker.group(1)
        lines.append(current)
        current = ""
    if current:
        lines.append(current)
    return lines


def _expand(value: str, env: dict[str, str]) -> str:
    return re.sub(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", lambda m: env.get(m.group(1), ""), value)


def parse_dockerfile(path: Path) -> dict:
    """Extract what the rootless executor can replay from a task Dockerfile."""
    env: dict[str, str] = {"PATH": _BASE_PATH}
    build_args: dict[str, str] = {}
    copies, baseline_copies, workdir, unreplayed = [], [], None, []
    for line in _logical_lines(Path(path).read_text(encoding="utf-8")):
        word, _, rest = line.partition(" ")
        word = word.upper()
        if word == "ARG":
            key, _, value = rest.strip().partition("=")
            # Docker unquotes a default (`ARG X="9.0"` is 9.0).
            build_args[key] = " ".join(shlex.split(value))
        elif word == "ENV":
            tokens = shlex.split(rest)
            pairs = (
                [tuple(t.split("=", 1)) for t in tokens]
                if "=" in tokens[0]
                else [(tokens[0], " ".join(tokens[1:]))]
            )
            for key, value in pairs:
                env[key] = _expand(value, {**build_args, **env})
        elif word == "COPY":
            tokens = [t for t in shlex.split(rest) if not t.startswith("--")]
            if any(t.startswith("--from") for t in shlex.split(rest)) or len(tokens) != 2:
                unreplayed.append(line[:160])
                continue
            copies.append((tokens[0], tokens[1]))
        elif word == "WORKDIR":
            workdir = _expand(rest.strip(), env)
        elif word == "RUN":
            found = re.findall(
                r'\bcp\s+"?(/app/[^"\s]+)"?\s+"?(/opt/verifier-baseline/[^"\s]+)"?', rest
            )
            baseline_copies.extend(found)
            replayed = (
                found
                or "git init" in rest
                or re.search(r"\bvenv\b", rest)
                or re.match(r"mkdir -p\s", rest)
            )
            if not replayed:
                unreplayed.append(line[:160])
    env.pop("DEBIAN_FRONTEND", None)
    return {
        "env": env,
        "copies": copies,
        "baseline_copies": baseline_copies,
        "workdir": workdir,
        "unreplayed": unreplayed,
    }


# --------------------------------------------------------------------------- staging


def _host(root: Path, container_path: str) -> Path:
    return root / container_path.lstrip("/")


def _copy(src: Path, dst: Path) -> None:
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True, symlinks=True)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=reviewer@fai-bench.local",
            "-c",
            "user.name=fai-bench",
            "-c",
            "init.defaultBranch=main",
            "-C",
            str(repo),
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def stage_rootless(
    task: phibench.PhiTask,
    root: Path,
    *,
    python: str,
    python_env: Path | None = None,
    include_tests: bool = True,
    include_solution: bool = True,
) -> dict:
    """Recreate the task image layout under ``root``; return the replay record.

    ``include_tests``/``include_solution`` exist for agent mode: the suite keeps
    ``tests/`` and ``solution/`` out of the agent's container and mounts them only
    for grading, so the agent cannot read the hidden cases or the reference patch.
    """
    package = task.package_root
    plan = parse_dockerfile(package / "environment" / "Dockerfile")
    if root.exists():
        raise ValueError(f"Staging directory already exists: {root}")
    for path in (
        "app/repo",
        "app/.timer",
        "app/workspace",
        "logs/verifier",
        "logs/agent",
        "logs/artifacts",
        "opt",
        "root",
        "tmp",
    ):
        (root / path).mkdir(parents=True, exist_ok=True)
    for src, dst in plan["copies"]:
        source = (package / src).resolve()
        if package not in source.parents and source != package:
            raise ValueError(f"COPY source escapes the package: {src}")
        target = _host(root, dst)
        if source.is_dir():
            _copy(source, target)
        else:
            _copy(source, target / source.name if dst.endswith("/") else target)
    repo = root / "app" / "repo"
    if repo.is_dir() and not (repo / ".git").exists():
        with (repo / ".gitignore").open("a", encoding="utf-8") as handle:
            handle.write("__pycache__/\n*.pyc\n")
        _git(repo, "init", "-q")
        _git(repo, "config", "core.fileMode", "false")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", "baseline (graded starting point)")
        shutil.rmtree(repo / ".git" / "logs", ignore_errors=True)
    for src, dst in plan["baseline_copies"]:
        _copy(_host(root, src), _host(root, dst))
    if include_tests:
        _copy(package / "tests", root / "tests")
    if include_solution and (package / "solution").is_dir():
        _copy(package / "solution", root / "solution")
    venv = plan["env"].get("VENV")
    if venv:
        target = _host(root, venv)
        if python_env is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(Path(python_env).resolve(), target_is_directory=True)
        else:
            subprocess.run(
                [python, "-m", "venv", str(target)], check=True, capture_output=True, text=True
            )
    return {
        "executor": "rootless",
        "fidelity": "approximate",
        "env": plan["env"],
        "workdir": plan["workdir"] or "/app/repo",
        "replayed_copies": [list(c) for c in plan["copies"]],
        "replayed_baseline_copies": [list(c) for c in plan["baseline_copies"]],
        "unreplayed_dockerfile_steps": plan["unreplayed"],
        "python_env": str(python_env) if python_env else f"fresh venv from {python}",
    }


def proot_argv(
    proot: str,
    root: Path,
    command: str,
    *,
    env: dict[str, str],
    cwd: str,
    extra_binds: list[tuple[Path, str]] = (),
) -> list[str]:
    binds = [(root / name, "/" + name) for name in ("app", "opt", "logs", "tmp", "root")]
    binds.append((root / "tests", "/tests"))
    binds.extend(extra_binds)
    argv = [proot]
    for host, container in binds:
        argv += ["-b", f"{Path(host).resolve()}:{container}"]
    argv += ["-w", cwd, "/usr/bin/env", "-i"]
    argv += [f"{key}={value}" for key, value in sorted(env.items())]
    return argv + ["HOME=/root", "bash", "-c", command]


def _run(argv: list[str], log: Path, timeout: float | None) -> dict:
    started = time.monotonic()
    if timeout is None:
        with log.open("w", encoding="utf-8") as handle:
            code = subprocess.run(
                argv, stdout=handle, stderr=subprocess.STDOUT, check=False
            ).returncode
        return {
            "exit_code": code,
            "timed_out": False,
            "seconds": round(time.monotonic() - started, 1),
            "log": str(log),
        }
    stderr = log.with_suffix(".stderr.log")
    run = _supervise(
        argv, Path.cwd(), dict(os.environ), log, stderr, started + timeout, step_limited=True
    )
    receipt = log.with_suffix(".process.json")
    receipt.write_text(json.dumps(run, indent=2), encoding="utf-8")
    if run["status"] in ("error", "cancelled") or (
        run["pid"] is not None and run["domain_empty"] is not True
    ):
        raise ValueError(f"Stage execution or process cleanup failed; inspect {receipt}")
    timed_out = run["status"] == "timeout"
    return {
        "exit_code": None if timed_out else run["returncode"],
        "timed_out": timed_out,
        "seconds": round(run["elapsed_seconds"], 1),
        "log": str(log),
        "stderr_log": str(stderr),
        "process_record": str(receipt),
    }


def _toml_seconds(task: phibench.PhiTask, section: str, top_key: str, default: float) -> float:
    """``[section] timeout_sec``, else top-level ``top_key``, else the runner default.

    The suite runner parses task.toml with tomllib/tomli, so this uses the same
    parser: comments after a table header, exponents and digit separators are
    handled by TOML itself rather than by a numeric-prefix regex.
    """
    data = tomllib.loads((task.package_root / "task.toml").read_text(encoding="utf-8"))
    table = data.get(section)
    value = table.get("timeout_sec") if isinstance(table, dict) else None
    if not _is_timeout(value):
        value = data.get(top_key)
    return float(value) if _is_timeout(value) else default


def _is_timeout(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value)) and value > 0
    except OverflowError:
        return False


def _verifier_timeout(task: phibench.PhiTask) -> float:
    # Lookup order and default as the suite runner (scripts/run_task.py, Task.verify_timeout):
    # most packages set no [verifier] timeout_sec and rely on the 3600 s default.
    return _toml_seconds(task, "verifier", "timeout_sec", 3600.0)


def _agent_timeout(task: phibench.PhiTask) -> float:
    # As the suite runner's Task.agent_timeout: [agent] timeout_sec, agent_timeout_sec, 5400 s.
    return _toml_seconds(task, "agent", "agent_timeout_sec", 5400.0)


def _landing(task, mode, candidate_patch, agent_command, root):
    binds = []
    if mode in phibench.CONTROLS:
        if mode != "noop" and not task.has_oracle:
            return None, binds
        binds.append((root / "solution", "/solution"))
        # The suite mounts the package at /task for reference runs; some packages (lh)
        # keep oracle.patch there instead of under solution/.
        binds.append((task.package_root, "/task"))
        return f"bash /solution/solve.sh {_CONTROL_FLAG[mode]}".strip(), binds
    if mode == "candidate":
        patch = Path(candidate_patch).resolve()
        binds.append((patch.parent, "/candidate"))
        return (
            f"git -C /app/repo apply --whitespace=nowarn /candidate/{shlex.quote(patch.name)}"
        ), binds
    return agent_command, binds


_PLUGIN_MOUNT = "/opt/inferrsi-plugin"
_PLUGIN_NOTE = """

## InferRSI

Use InferRSI for this task. The InferRSI Codex plugin is at `{mount}`: read
`{mount}/skills/inferrsi/SKILL.md` and run InferRSI with
`python -X utf8 {mount}/skills/inferrsi/scripts/inferrsi.py <command>`.
"""


def stage_inferrsi_plugin(root: Path, plugin: Path) -> dict:
    """Put a built InferRSI Codex plugin in the agent's tree and say to use InferRSI.

    This is the plugin's standard use without a client that can import its archive:
    the plugin directory plus a prompt naming it. Retrieval and skill selection stay
    with the agent. Returns the record of the staged plugin and the original
    instruction for restoring before grading.
    """
    plugin = Path(plugin).resolve()
    launcher = plugin / "skills" / "inferrsi" / "scripts" / "inferrsi.py"
    manifest = plugin / "runtime" / "manifest.json"
    for required in (
        plugin / "plugin.json",
        plugin / "skills" / "inferrsi" / "SKILL.md",
        launcher,
        manifest,
    ):
        if not required.is_file():
            raise ValueError(
                f"Not a built InferRSI Codex plugin (missing {required}); "
                "build from source with tools/plugins/build_codex_plugin.py"
            )
    _copy(plugin, _host(root, _PLUGIN_MOUNT))
    instruction_path = root / "app" / "instruction.md"
    instruction = instruction_path.read_text(encoding="utf-8")
    instruction_path.write_text(
        instruction + _PLUGIN_NOTE.format(mount=_PLUGIN_MOUNT), encoding="utf-8"
    )
    runtime = json.loads(manifest.read_text(encoding="utf-8"))
    return {
        "usage": "plugin directory + prompt",
        "plugin": str(plugin),
        "mount": _PLUGIN_MOUNT,
        "plugin_version": json.loads((plugin / "plugin.json").read_text(encoding="utf-8")).get(
            "version"
        ),
        "runtime_version": runtime.get("runtime_version"),
        "content_sha256": runtime.get("content_sha256"),
        "note": _PLUGIN_NOTE.format(mount=_PLUGIN_MOUNT).strip(),
        "original_instruction": instruction,
    }


def run_rootless(
    task: phibench.PhiTask,
    mode: str,
    out: Path,
    *,
    proot: str,
    python: str,
    python_env: Path | None = None,
    candidate_patch: Path | None = None,
    agent_command: str | None = None,
    agent_env: dict[str, str] | None = None,
    inferrsi_plugin: Path | None = None,
) -> dict:
    root = out / "root"
    # The suite does not put tests/ or solution/ in the agent's container: they are
    # mounted only for grading. Keep that split here, or an agent could read the
    # hidden cases and the reference patch before it edits anything.
    agent_step = mode == "agent"
    verifier_timeout = _verifier_timeout(task)
    landing_timeout = (
        _agent_timeout(task)
        if agent_step
        else _CONTROL_LANDING_TIMEOUT
        if mode in phibench.CONTROLS
        else None
    )
    record = stage_rootless(
        task,
        root,
        python=python,
        python_env=python_env,
        include_tests=not agent_step,
        include_solution=not agent_step,
    )
    record["grading_assets_exposed_to_agent"] = not agent_step
    original_instruction = None
    if inferrsi_plugin is not None:
        staged = stage_inferrsi_plugin(root, inferrsi_plugin)
        original_instruction = staged.pop("original_instruction")
        record["inferrsi"] = staged
    env = dict(record.pop("env"))
    # proot runs every step under `env -i`, which would drop the host's GPU selection: a
    # run reserved on one card would see them all and land on GPU 0. Docker gets the same
    # selection from --gpus.
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
        record["cuda_visible_devices"] = os.environ["CUDA_VISIBLE_DEVICES"]
    workdir = record.pop("workdir")
    landing, binds = _landing(task, mode, candidate_patch, agent_command, root)
    if landing is None:
        record.update(status="skipped", reason="task ships no reference landing for this control")
        return record
    if agent_step:
        # proot leaves the host filesystem visible, the suite clone included; cover the clone
        # with an empty directory so the agent cannot read tests/ or solution/ from there.
        hidden = out / "suite-hidden"
        hidden.mkdir()
        binds.append((hidden, str(task.suite_root)))
    stage_env = {**env, "PHI_TASK": task.task_id, "PHI_INSTRUCTION": "/app/instruction.md"}
    # proot passes its environment as argv, so a value put there is visible in `ps` on a
    # shared host. Hand the agent step a mode-600 file inside its own root instead and
    # remove it once the step is over.
    env_file = root / "root" / ".phi-agent-env"
    if agent_env:
        env_file.write_text(
            "".join(f"{name}={shlex.quote(value)}\n" for name, value in sorted(agent_env.items())),
            encoding="utf-8",
        )
        env_file.chmod(0o600)
        landing = "set -a; . /root/.phi-agent-env; set +a; " + landing
    try:
        record["landing"] = {
            "command": landing,
            **_run(
                proot_argv(proot, root, landing, env=stage_env, cwd=workdir, extra_binds=binds),
                out / "landing.log",
                landing_timeout,
            ),
        }
    finally:
        if env_file.exists():
            env_file.unlink()
    if original_instruction is not None:
        # Hand the grader the task's own statement, as without the InferRSI note.
        (root / "app" / "instruction.md").write_text(original_instruction, encoding="utf-8")
    capture_binds = [(task.package_root / "pre_artifacts.sh", "/phi/pre_artifacts.sh")]
    record["capture"] = _run(
        proot_argv(
            proot,
            root,
            "bash /phi/pre_artifacts.sh",
            env=env,
            cwd=workdir,
            extra_binds=capture_binds,
        ),
        out / "capture.log",
        verifier_timeout,
    )
    verifier = root / "logs" / "verifier"
    if agent_step:
        # Grade from a clean slate: nothing the agent wrote under /tests or /logs/verifier
        # (a planted reward.json, say) may survive into the score.
        shutil.rmtree(root / "tests", ignore_errors=True)
        _copy(task.package_root / "tests", root / "tests")
        shutil.rmtree(verifier, ignore_errors=True)
        verifier.mkdir()
    record["grade"] = _run(
        proot_argv(proot, root, "bash /tests/test.sh", env=env, cwd=workdir),
        out / "verify.log",
        verifier_timeout,
    )
    record["artifacts"] = str(root / "logs" / "artifacts")
    record["verifier_dir"] = str(verifier)
    landed = record["landing"]["exit_code"] == 0
    if agent_step and not landed:
        # The suite runner grades whatever an agent left, timed out or failed alike.
        record["warnings"] = [
            "agent_timed_out" if record["landing"]["timed_out"] else "agent_exited_nonzero"
        ]
    record["status"] = "graded" if landed or agent_step else "landing_failed"
    if record["status"] == "graded" and record["capture"]["exit_code"] != 0:
        record["status"] = "capture_failed"
    return record


def docker_argv(
    task: phibench.PhiTask, mode: str, out: Path, *, python: str, runner_args: list[str] = ()
) -> list[str]:
    if mode not in phibench.CONTROLS:
        raise ValueError(
            "The docker executor runs reference controls only; score candidates "
            "with the suite runner's own --agent options via runner arguments"
        )
    return [
        python,
        str(task.suite_root / "scripts" / "run_task.py"),
        "--task",
        task.task_id,
        "--agent",
        "oracle",
        "--oracle-variant",
        mode,
        "--runs-dir",
        str(out),
        "--run-name",
        f"{task.name}-{mode}",
        *runner_args,
    ]


def run_docker(
    task: phibench.PhiTask, mode: str, out: Path, *, python: str, runner_args: list[str] = ()
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    record = {
        "executor": "docker",
        "fidelity": "suite-reference",
        "grade": _run(
            docker_argv(task, mode, out, python=python, runner_args=runner_args),
            out / "runner.log",
            None,
        ),
    }
    run_dir = out / f"{task.name}-{mode}"
    record["verifier_dir"] = str(run_dir / "verifier")
    record["artifacts"] = str(run_dir / "artifacts")
    run_json = run_dir / "run.json"
    if run_json.is_file():
        runner = json.loads(run_json.read_text(encoding="utf-8"))
        record["runner_status"] = runner.get("status")
        # The runner keeps verifier_timed_out and its other stage failures in run.json, not in
        # the verifier directory; carry them into the score.
        record["runner_hard_fail_reasons"] = [str(r) for r in runner.get("hard_fail_reasons") or []]
        if runner.get("status") == "skipped":
            record.update(status="skipped", reason=runner.get("skip_reason"))
            return record
    record["status"] = "graded"
    return record


# --------------------------------------------------------------------------- entry points


def run_mode(
    task: phibench.PhiTask,
    mode: str,
    out: Path,
    *,
    executor: str,
    proot: str | None = None,
    python: str | None = None,
    python_env: Path | None = None,
    candidate_patch: Path | None = None,
    agent_command: str | None = None,
    agent_env: dict[str, str] | None = None,
    inferrsi_plugin: Path | None = None,
    runner_args: list[str] = (),
) -> dict:
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")
    if executor not in EXECUTORS:
        raise ValueError(f"Unknown executor: {executor}")
    if (mode == "candidate") != (candidate_patch is not None):
        raise ValueError("--candidate-patch is required for, and only for, mode candidate")
    if (mode == "agent") != bool(agent_command):
        raise ValueError("--agent-command is required for, and only for, mode agent")
    if mode != "agent" and agent_env:
        raise ValueError("--agent-env is only for mode agent")
    if inferrsi_plugin is not None and (mode != "agent" or executor != "rootless"):
        raise ValueError("--inferrsi-plugin is only for mode agent with the rootless executor")
    python = python or sys.executable
    out = Path(out) / mode
    if out.exists():
        raise ValueError(f"Output directory already exists: {out}")
    out.mkdir(parents=True)
    if executor == "docker":
        record = run_docker(task, mode, out, python=python, runner_args=list(runner_args))
    else:
        if not proot or not shutil.which(proot):
            raise ValueError("The rootless executor needs a proot binary (--proot)")
        record = run_rootless(
            task,
            mode,
            out,
            proot=proot,
            python=python,
            python_env=python_env,
            candidate_patch=candidate_patch,
            agent_command=agent_command,
            agent_env=agent_env,
            inferrsi_plugin=inferrsi_plugin,
        )
    record = {"suite": phibench.SUITE, "task": task.describe(), "mode": mode, **record}
    if record.get("status") == "graded":
        record["score"] = phibench.read_reward(Path(record["verifier_dir"]))
        reasons = record["score"]["hard_fail_reasons"]
        grade = record["grade"]
        # As the suite runner does (rc in 124/137): a grader cut off at its timeout, by us or
        # by its own `timeout`/a kill, is a hard fail.
        if (
            grade.get("timed_out") or grade.get("exit_code") in (124, 137)
        ) and "verifier_timed_out" not in reasons:
            reasons.append("verifier_timed_out")
        reasons.extend(r for r in record.get("runner_hard_fail_reasons", ()) if r not in reasons)
        if record["score"]["reward"] is None:
            # As the suite runner does: no readable reward is a failed run, not a score.
            if "no_reward_file" not in reasons:
                reasons.append("no_reward_file")
        if "verifier_timed_out" in reasons:
            # A grader cut off at its timeout measured nothing, even when it left a reward
            # behind: keep the raw score for audit, but never report it as a valid grade.
            record["status"] = "verifier_timeout"
        elif record["score"]["reward"] is None:
            record["status"] = "no_reward"
        patch = Path(record["artifacts"]) / "model.patch"
        record["model_patch_bytes"] = patch.stat().st_size if patch.is_file() else None
    (out / "result.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return record


def selfcheck(
    task: phibench.PhiTask, out: Path, *, oracle_tolerance: float | None, **options
) -> dict:
    """Run noop, negative and oracle, then judge them with the suite's expectations."""
    phibench.validate_oracle_tolerance(oracle_tolerance)
    results = {control: run_mode(task, control, out, **options) for control in phibench.CONTROLS}
    assessment = phibench.assess_controls(
        task,
        {control: result.get("score") for control, result in results.items()},
        oracle_tolerance=oracle_tolerance,
    )
    assessment["runs"] = {
        control: {
            "status": result.get("status"),
            "score": result.get("score"),
            "result": str(Path(out) / control / "result.json"),
        }
        for control, result in results.items()
    }
    executor = options.get("executor")
    assessment["executor"] = executor
    if executor == "rootless":
        assessment["fidelity_note"] = (
            "rootless replay of the task image; Dockerfile steps it "
            "did not run are listed in each result.json"
        )
    Path(out, "selfcheck.json").write_text(
        json.dumps(assessment, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return assessment


def list_command(root: Path) -> list[dict]:
    return [task.describe() for task in phibench.list_tasks(root)]


def _openrsi_command(args) -> tuple[dict | list, int]:
    from inferrsi.benchmark.external import openrsi

    tasks = openrsi.list_tasks(args.root)
    if args.external_action == "list":
        return tasks, 0
    if args.task not in {task["task"] for task in tasks}:
        raise ValueError("Unknown OpenRSI task; use external list --suite openrsi")
    mode = "oracle" if args.external_action == "selfcheck" else args.mode
    if mode not in ("agent", "oracle") or args.executor != "docker":
        raise ValueError("OpenRSI requires docker and mode agent or oracle")
    for key in (
        "proot",
        "python",
        "python_env",
        "runner_arg",
        "candidate_patch",
        "agent_command",
        "agent_env",
        "inferrsi_plugin",
        "oracle_tolerance",
    ):
        if getattr(args, key, None) is not None:
            raise ValueError(f"--{key.replace('_', '-')} is only supported by Phi-Bench")
    if not args.gpus or not re.fullmatch(r"[0-9]+", args.gpus):
        raise ValueError("OpenRSI requires one GPU index via --gpus")
    options = []
    if mode == "agent":
        if not args.agent or args.agent == "oracle":
            raise ValueError("OpenRSI agent mode requires a non-oracle --agent")
        agent = args.agent
        for key in ("model", "reasoning_effort", "agent_auth"):
            if value := getattr(args, key):
                options.extend(["--" + key.replace("_", "-"), value])
    else:
        if any(
            getattr(args, k, None) for k in ("agent", "model", "reasoning_effort", "agent_auth")
        ):
            raise ValueError("OpenRSI oracle does not accept agent options")
        agent = "oracle"

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    directory = output / mode
    directory.mkdir(mode=0o700)
    logs = directory / "logs"
    argv = [
        "rsi-harness",
        "run",
        str((args.root / "tasks" / args.task).resolve()),
        "--agent",
        agent,
        "--gpus",
        args.gpus,
        "--logs-root",
        str(logs),
        *options,
    ]
    result = {
        "suite": openrsi.SUITE,
        "task": args.task,
        "mode": mode,
        "agent": agent,
        "gpus": args.gpus,
        "model": getattr(args, "model", None),
    }
    # Keep the harness's shared data root for GPU leases; only logs are per invocation.
    try:
        result["returncode"] = subprocess.run(argv, stdout=sys.stderr, check=False).returncode
    except OSError as exc:
        result.update(returncode=None, launch_error=type(exc).__name__)
    if result["returncode"] != 0:
        result["status"] = "runner_failed"
    else:
        try:
            result.update(openrsi.read_result(logs, args.task, agent))
        except OSError:
            result.update(
                status="invalid_result", result_error="RSI-Harness result is missing or unreadable"
            )
        except UnicodeError:
            result.update(
                status="invalid_result", result_error="RSI-Harness result is not valid UTF-8"
            )
        except json.JSONDecodeError:
            result.update(
                status="invalid_result", result_error="RSI-Harness result is not valid JSON"
            )
        except (ValueError, OverflowError) as exc:
            result.update(status="invalid_result", result_error=str(exc))
        else:
            result["status"] = "graded"
    if mode == "oracle":
        result.update(openrsi.assess_oracle(result))
    ok = result["verdict"] == "PASS" if mode == "oracle" else result["status"] == "graded"
    text = json.dumps(result, indent=2) + "\n"
    (directory / "result.json").write_text(text, encoding="utf-8")
    if args.external_action == "selfcheck":
        (output / "selfcheck.json").write_text(text, encoding="utf-8")
    return result, 0 if ok else 1


def command(args) -> tuple[dict | list, int]:
    """CLI adapter: returns (printable result, exit status)."""
    if args.suite == "openrsi":
        return _openrsi_command(args)
    for key in ("gpus", "agent", "model", "reasoning_effort", "agent_auth"):
        if getattr(args, key, None) is not None:
            raise ValueError(f"--{key.replace('_', '-')} requires --suite openrsi")
    root = Path(args.root)
    if args.external_action == "list":
        return list_command(root), 0
    task = phibench.get_task(root, args.task)
    options = {
        "executor": args.executor,
        "proot": args.proot,
        "python": args.python,
        "python_env": args.python_env,
        "runner_args": args.runner_arg or [],
    }
    agent_env = {}
    for name in getattr(args, "agent_env", None) or []:
        if name not in os.environ:
            raise ValueError(f"--agent-env {name}: not set in this process")
        agent_env[name] = os.environ[name]
    if args.external_action == "selfcheck":
        result = selfcheck(
            task, Path(args.output), oracle_tolerance=args.oracle_tolerance, **options
        )
        return result, 0 if result["verdict"] == "PASS" else 1
    result = run_mode(
        task,
        args.mode,
        Path(args.output),
        candidate_patch=args.candidate_patch,
        agent_command=args.agent_command,
        agent_env=agent_env,
        inferrsi_plugin=getattr(args, "inferrsi_plugin", None),
        **options,
    )
    return result, 0 if result.get("status") == "graded" else 1


__all__ = [
    "EXECUTORS",
    "MODES",
    "command",
    "docker_argv",
    "list_command",
    "parse_dockerfile",
    "proot_argv",
    "run_mode",
    "selfcheck",
    "stage_inferrsi_plugin",
    "stage_rootless",
]
