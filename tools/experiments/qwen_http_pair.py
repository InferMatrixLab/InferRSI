"""Run two isolated Codex optimizations against the same packaged HTTP grader."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

from inferrsi.benchmark import summary as metrics

NAME = "vllm-omni-qwen-image-npu"
TASK = Path(__file__).resolve().parents[2] / "src/inferrsi/benchmark/tasks" / NAME
SPEC = json.loads((TASK / "task.json").read_bytes())
ARMS = ("codex", "codex-inferrsi")


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def git(repo, *args):
    return subprocess.check_output(["git", "-c", "core.autocrlf=false", *args], cwd=repo)


def fetch_engine(parent):
    """Fetch the named fork branch once, outside the offline measurement containers."""
    parent = parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    repo = parent / "engine"
    revision = SPEC["revision"]
    if not repo.exists():
        git(parent, "clone", "--single-branch", "--branch", SPEC["branch"], "--no-tags",
            "--depth=1", "--no-checkout", "--", SPEC["repository"], str(repo))
        if git(repo, "rev-parse", "HEAD").decode().strip() != revision:
            git(repo, "fetch", "--no-tags", "--depth=1", "origin", revision)
        git(repo, "checkout", "--quiet", "--detach", revision)
    if (not (repo / ".git").is_dir()
            or git(repo, "rev-parse", "HEAD").decode().strip() != revision):
        raise ValueError("Engine checkout does not match the pinned revision")
    return repo


def prepare(tree, source, plugin):
    # The agent sees a clean copy without any upstream history or previous solutions.
    tree.mkdir(parents=True)
    for name in ("vllm_omni", "README.md", "pyproject.toml", "LICENSE"):
        src = source / name
        if src.is_dir():
            shutil.copytree(src, tree / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copyfile(src, tree / name)
    git(tree, "init", "-q")
    # The reduced checkout omits the engine's root .gitignore. Syntax checks
    # must not leak interpreter bytecode into a text patch.
    exclude = tree / ".git/info/exclude"
    exclude.parent.mkdir(exist_ok=True)
    with exclude.open("a", encoding="utf-8") as stream:
        stream.write("\n__pycache__/\n*.py[cod]\n")
    git(tree, "add", "-f", "vllm_omni")
    git(tree, "-c", "user.name=Benchmark", "-c", "user.email=benchmark@example.invalid",
        "commit", "--quiet", "-m", SPEC["revision"])
    if plugin:
        shutil.copytree(plugin, tree / "inferrsi-plugin")


PLUGIN_CLI = "inferrsi-plugin/skills/inferrsi/scripts/inferrsi.py"


def plugin_events(items, assisted):
    """Verify three distinct successful CLI responses and link a read to a pinned hit."""
    commands, hits = [], {}
    for event in items:
        if event["type"] != "command_execution" or event.get("exit_code") != 0:
            continue
        command = event["command"]
        if not re.search(r"(?i)\binferrsi(?:\.py|\.exe|\.cmd)?['\"]?\s+", command):
            continue
        if not assisted:
            raise ValueError("Unexpected InferRSI command in plain Codex arm")
        # Codex records a shell wrapper (pwsh -Command or bash -lc) on some hosts.
        wrapper = re.split(r"\s+(?:-Command|-lc|-c)\s+", command, maxsplit=1, flags=re.I)
        if len(wrapper) == 2:
            shell = shlex.split(wrapper[0].replace("\\", "/"))
            if (not shell or Path(shell[0]).stem.lower() not in {"pwsh", "powershell", "bash",
                                                                "zsh", "sh"}
                    or any(flag.lower() not in {"-noprofile", "-noninteractive"}
                           for flag in shell[1:])):
                continue
        script = wrapper[-1]
        if script[:1] in ("'", '"') and script.endswith(script[0]):
            script = script[1:-1]
        if re.search(r"[;&|<>\n]", script):
            continue
        try:
            argv = shlex.split(script.replace("\\", "/"))
            response = json.loads(event.get("aggregated_output", ""))
        except ValueError:
            continue
        if (not isinstance(response, dict) or len(argv) < 6
                or argv[:4] != ["python", "-X", "utf8", PLUGIN_CLI]):
            continue
        args = argv[4:]
        if (not commands and args == ["read", "--task", "task-performance"]
                and response.get("name") == "task-performance" and response.get("instructions")):
            commands.append(command)
        elif (commands and args[0] == "find" and "--no-external" in args and "--json" in args):
            for hit in response.get("items", []):
                read = hit.get("read_args", [])
                if (len(read) >= 4 and read[0] == "read" and "--revision" in read
                        and read.index("--revision") + 1 < len(read)):
                    hits[(read[1], read[read.index("--revision") + 1])] = command
        elif (hits and args[0] == "read" and response.get("ref") == args[1]
              and "--revision" in args and args[args.index("--revision") + 1:][:1]
              == [response.get("revision")]
              and response.get("content") and (args[1], response.get("revision")) in hits):
            return [commands[0], hits[(args[1], response["revision"])], command]
    if assisted:
        raise ValueError("Missing task read, local search or matching knowledge read")
    return commands


def agent_environment():
    # Standalone CLI processes have their own sandbox and no desktop package identity.
    parent_only = {"PYTHONPATH", "PYTHONHOME", "CODEX_APP_TOOLS_PIPE_PATH",
                   "CODEX_WINDOWS_REGISTERED_CORE", "CODEX_WINDOWS_SANDBOX_PACKAGE_FAMILY"}
    return {k: v for k, v in os.environ.items() if k not in parent_only}


def propose(tree, destination, history, *, assisted, step, limit, codex, model, timeout):
    destination.mkdir(parents=True)
    prompt = (TASK / "TASK.md").read_text(encoding="utf-8") + f"""
You are the optimizer in a frozen benchmark. This is submission {step} of at most {limit}.
The host owns execution and feedback. Work only in this directory. Read the engine and
make ONE real cumulative edit here. Do not run a server, benchmarks, install software,
use the network or edit Git history. No shell commands outside the checkout. You may
use local source inspection and CPU syntax checks. The host will grade after you exit.
Keep each attempt focused. Finish with a short hypothesis, edits, risks and expected
effect. The editable tree starts from the best accepted candidate or original baseline.
A2 910B1, Python 3.12, torch 2.10.0, vLLM 0.31.0, Diffusers 0.42.0.
Feedback (seconds, higher speedup is better):
{json.dumps(history, ensure_ascii=False)}
"""
    if assisted:
        prompt += f"""
Use the supplied InferRSI plugin in inferrsi-plugin. Read skills/inferrsi/SKILL.md there.
This is an already frozen benchmark optimization. No interactive project intake.
After reading SKILL.md, run these three commands in order, each in a SEPARATE shell call.
Use the exact Python prefix shown, no pipes, variables, output redirection or truncation.
python -X utf8 {PLUGIN_CLI} read --task task-performance
python -X utf8 {PLUGIN_CLI} find "YOUR QUERY" --no-external --limit 2 --json
python -X utf8 {PLUGIN_CLI} READ_ARGS
Replace YOUR QUERY with a relevant search. Replace READ_ARGS with the arguments from
a returned item's read_args, including read, the qualified ref and pinned revision.
Use a nonempty material read. If a search has no hits, try a broader query.
Do not open a second campaign. Cite the actual receipt or knowledge ID and how you used it.
"""
    else:
        prompt += "\nWork independently from local source and feedback with no plugins or skills.\n"
    (destination / "prompt.txt").write_text(prompt, encoding="utf-8")
    cmd = [codex, "exec", "--ignore-user-config", "--ephemeral", "--json",
           "--sandbox", "workspace-write", "-m", model]
    if os.name == "nt":
        cmd += ["-c", 'windows.sandbox="unelevated"']
    cmd.append("-")
    with (destination / "events.jsonl").open("wb") as events, (
            destination / "agent.log").open("wb") as err:
        proc = subprocess.run(cmd, input=prompt.encode("utf-8"), cwd=tree, env=agent_environment(),
                              timeout=timeout, stdout=events, stderr=err)
    proc.check_returncode()
    info = parse_turn(destination, assisted)
    write(destination / "turn.json", info)
    git(tree, "add", "-A", "--", "vllm_omni")
    patch = git(tree, "diff", "--cached", "--no-ext-diff", "--no-renames", "HEAD",
                "--", "vllm_omni")
    (destination / "engine.patch").write_bytes(patch)
    (destination / "candidate.py").write_text(repr(patch.decode("utf-8")) + "\n",
                                              encoding="utf-8", newline="\n")
    return info


def parse_turn(destination, assisted):
    rows = [json.loads(line) for line in (destination / "events.jsonl").read_bytes().splitlines()]
    turns = [r for r in rows if r["type"] == "turn.completed"]
    if len(turns) != 1:
        raise ValueError("Incomplete agent turn")
    items = [r["item"] for r in rows if r["type"] == "item.completed"]
    if any("registered Core process has no package identity" in i.get("aggregated_output", "")
           for i in items if i.get("exit_code") == -1):
        raise RuntimeError("Codex CLI sandbox failed to start")
    commands = plugin_events(items, assisted)
    info = {"usage": turns[0].get("usage"), "plugin_commands": commands,
            "thread": next(r["thread_id"] for r in rows if r["type"] == "thread.started"),
            "summary": "\n".join(i["text"] for i in items if i["type"] == "agent_message")[-1800:]}
    return info


def run_container_script(command, *, folder, env, timeout):
    """Let Bash run its cleanup trap on timeout, even while docker exec is blocked."""
    run_id = uuid.uuid4().hex
    proc = subprocess.Popen(command, env={**env, "QWEN_RUN_ID": run_id}, start_new_session=True)
    try:
        rc = proc.wait(timeout=timeout)
        if rc:
            raise subprocess.CalledProcessError(rc, command)
    except BaseException:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=30)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        # A wedged or interrupted Docker client can leave the container alive.
        # Use the unique label even if creation never returned a container ID.
        if not (folder / "copy-pending").exists():
            ids = subprocess.check_output(
                ["docker", "ps", "-aq", "--no-trunc", "--filter", "label=inferrsi.run=" + run_id],
                text=True, timeout=30).splitlines()
            for cid in ids:
                if re.fullmatch("[0-9a-f]{64}", cid):
                    subprocess.run(["docker", "rm", "-f", cid], check=True, timeout=30)
        raise


def container_run(args, folder, candidate=None):
    extra = [str(candidate), str(args.reference)] if candidate else []
    env = dict(os.environ, QWEN_IMAGE=args.image, QWEN_REPO=str(args.repo.resolve()),
               QWEN_PRIVILEGED=str(int(args.privileged)),
               QWEN_MODEL=str(Path(args.model_path).resolve()),
               QWEN_RUNTIME=str(TASK.parents[3]))
    run_container_script(["bash", str(Path(__file__).with_name("qwen_http_container.sh")),
                          str(folder), *extra], folder=folder, timeout=args.grade_timeout, env=env)
    if (folder / "image-id").read_text().strip() != args.image:
        raise ValueError("Container image changed")
    if (folder / "privileged").read_text().strip() != str(args.privileged).lower():
        raise ValueError("Unexpected container privilege mode")
    return folder / "result"


def container_evidence(folder, privileged, image=None):
    record = {name: (folder / name).read_text().strip()
              for name in ("image-id", "container-id", "exit-code", "privileged")}
    if (record["exit-code"] != "0" or record["privileged"] != str(privileged).lower()
            or not re.fullmatch("sha256:[0-9a-f]{64}", record["image-id"])
            or not re.fullmatch("[0-9a-f]{64}", record["container-id"])
            or (image and record["image-id"] != image)):
        raise ValueError("Invalid container evidence")
    return record


def transport_run(args, folder, candidate, output):
    from inferrsi.harness.executor.local_process import execute_command

    marker = folder / "transport-id"
    if not marker.exists():
        marker.write_text(uuid.uuid4().hex, encoding="ascii")
    run_id = marker.read_text(encoding="ascii")
    env = dict(os.environ, QWEN_PRIVILEGED=str(int(args.privileged)), QWEN_RUN_ID=run_id,
               QWEN_DEADLINE=str(int(time.time()) + args.grade_timeout))
    # Leave a grace period for the device-side trap and final artifact download.
    record = execute_command(
        (sys.executable, str(args.transport), str(candidate), str(output)),
        Path.cwd(), folder / ("transport-" + uuid.uuid4().hex),
        time.monotonic() + args.grade_timeout + 90, environment=env, include_cleanup=True)
    write(folder / "transport.json", record)
    if (record["status"] != "completed" or record["returncode"] != 0
            or not record["cleanup_verified"]):
        raise RuntimeError(f"Check remote cleanup for {run_id} before resuming. See {folder}")


def grade(args, folder):
    output = folder / "measurement"
    candidate = folder / "candidate.py"
    if not (output / "result.json").exists():
        if args.image:
            result = container_run(args, folder / "container", candidate)
            result.rename(output)
        else:
            transport_run(args, folder, candidate, output)
        write(folder / "execution.json", {"status": "completed", "returncode": 0})
    evidence = container_evidence(folder / "container" if args.image else folder,
                                  args.privileged, args.frozen["image"])
    if args.transport and ((folder / "run-id").read_text().strip()
                           != (folder / "transport-id").read_text().strip()):
        raise ValueError("Wrong remote measurement")
    # Recompute all score and quality fields from the returned raw evidence.
    from inferrsi.harness.executor import run_task_protocol

    settings = {"reference_files": args.frozen["reference_files"]}
    score = run_task_protocol(TASK, args.frozen["protocol_sha256"], "assess",
                              directory=folder, settings=settings,
                              execution=json.loads((folder / "execution.json").read_bytes()))
    if score["status"] not in ("completed", "candidate_failure"):
        raise ValueError(f"No score for {folder.name}")
    result = {k: score[k] for k in ("baseline_s", "candidate_s", "speedup", "raw_speedup",
                                    "quality_passed", "reduction_pct", "ssim", "psnr_db",
                                    "target_met", "verdict", "patch_sha256", "device")}
    result["container_id"] = evidence["container-id"]
    result["ci_sha256"] = digest(output / "ci/receipt.json")
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_arm(args, arm):
    root = args.out / arm
    assisted = arm == ARMS[1]
    best = None
    best_score = 1.0
    history = [{"baseline": args.frozen["baseline"]}]
    steps = []
    seen = set()
    started = time.monotonic()
    for number in range(1, args.steps + 1):
        folder = root / f"step{number:02d}"
        tree = root / f"work{number:02d}"
        if not folder.exists():
            prepare(tree, args.source, args.plugin if assisted else None)
            if best:
                git(tree, "apply", "--index", str(best / "engine.patch"))
            turn = propose(tree, folder, history, assisted=assisted, step=number, limit=args.steps,
                           codex=args.codex, model=args.model, timeout=args.agent_timeout)
        else:
            turn = parse_turn(folder, assisted)
            if turn != json.loads((folder / "turn.json").read_bytes()):
                raise ValueError("Agent turn changed")
        if assisted and any(digest(tree / "inferrsi-plugin" / name) != sha
                            for name, sha in args.frozen["plugin"].items()):
            raise ValueError("Supplied plugin changed")
        patch = folder / "engine.patch"
        if not patch.stat().st_size or digest(patch) in seen:
            result = {"verdict": "FAIL", "reason": "empty_or_duplicate_patch"}
        else:
            seen.add(digest(patch))
            result = grade(args, folder)
            if result["patch_sha256"] != digest(patch):
                raise ValueError("Wrong candidate patch")
        accepted = bool(result.get("quality_passed") and result["speedup"] > best_score)
        if accepted:
            best, best_score = folder, result["speedup"]
        steps.append({"step": number, "accepted": accepted, "result": result,
                      "usage": turn["usage"], "thread": turn["thread"]})
        write(root / "steps.json", steps)
        print(arm, number, result, flush=True)
        history.append({"step": number, "accepted": accepted, "result": result,
                        "previous_agent": turn["summary"]})

    final = root / "final"
    if not final.exists():
        final.mkdir()
        if best:
            shutil.copyfile(best / "engine.patch", final / "engine.patch")
            shutil.copyfile(best / "candidate.py", final / "candidate.py")
        else:
            (final / "engine.patch").write_bytes(b"")
            shutil.copyfile(TASK / "baseline.py", final / "candidate.py")
    result = grade(args, final)
    expected = digest(best / "engine.patch") if best else hashlib.sha256().hexdigest()
    if result["patch_sha256"] != expected:
        raise ValueError("Final patch is not the selected patch")
    usage = {key: sum(s["usage"][key] for s in steps)
             if all(type((s["usage"] or {}).get(key)) is int for s in steps) else None
             for key in ("input_tokens", "output_tokens", "cached_input_tokens")}
    adopted = sum(s["accepted"] for s in steps)
    if usage["input_tokens"] is not None and usage["output_tokens"] is not None:
        usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
    summary = {"arm": arm, "step_acceptance_rate": adopted / len(steps),
               "selected": best.name if best else "baseline",
               "submitted_steps": len(steps), "accepted_steps": adopted,
               "usage": usage, "final": result,
               "invocation_seconds": round(time.monotonic() - started, 3)}
    write(root / "summary.json", summary)
    return summary


def freeze(args):
    p = args.out / "plan.json"
    protocol = digest(TASK / "optimization.py")
    baseline = args.reference
    evidence = container_evidence(baseline.parent, args.privileged, args.image)
    quality = json.loads((baseline / "accuracy/accuracy.json").read_bytes())
    performance = json.loads((baseline / "performance/summary.json").read_bytes())
    if (quality["accuracy_passed"] is not True or performance["failed_requests"]
            or performance["completed_requests"] != SPEC["measurement"]["requests"]):
        raise ValueError("Invalid clean reference")
    plan = {"task": SPEC["id"], "revision": SPEC["revision"], "steps": args.steps,
            "selection": "fastest_quality_passing_improvement_then_independent_retest",
            "accuracy_scope": "one independent T2I case, distinct from all six timed prompts",
            "repeats": args.repeats, "model_revision": SPEC["model_revision"],
            "image": evidence["image-id"], "baseline_container": evidence["container-id"],
            "privileged": args.privileged, "parallel": args.parallel,
            "benchmark_metrics": metrics.POLICY,
            "transport": digest(args.transport) if args.transport else None,
            "task_files": {f.name: digest(f) for f in TASK.iterdir() if f.is_file()},
            "agent_model": args.model, "agent_timeout": args.agent_timeout,
            "grade_timeout": args.grade_timeout, "protocol_sha256": protocol,
            "reference_files": {name: digest(baseline / name) for name in SPEC["reference_files"]},
            "baseline": {"latency_median_s": performance["latency_median_s"],
                         "ssim": quality["metrics"]["ssim"],
                         "psnr_db": quality["metrics"]["psnr_db"]},
            "plugin": {name: digest(args.plugin / name) for name in
                       ("runtime/manifest.json", "runtime/payload.zip", "runtime/launcher.py",
                        "skills/inferrsi/SKILL.md", "skills/inferrsi/scripts/inferrsi.py")}}
    if p.exists():
        if json.loads(p.read_bytes()) != plan:
            raise ValueError("Frozen comparison plan changed")
    else:
        write(p, plan)
    return plan


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path,
                        help="Existing pinned vLLM-Omni clone (default: fetch the task branch)")
    parser.add_argument("--reference", type=Path, help="Downloaded clean CI for --transport")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--plugin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--codex", default="codex.exe" if os.name == "nt" else "codex")
    parser.add_argument("--steps", type=int, choices=range(1, SPEC["max_rounds"] + 1),
                        default=2, help="Submissions per arm per repeat (default 2)")
    parser.add_argument("--repeats", type=int, default=1, help="Independent pairs (default 1)")
    parser.add_argument("--agent-timeout", type=int, default=1200)
    parser.add_argument("--grade-timeout", type=int, default=5100)
    evaluation = parser.add_mutually_exclusive_group(required=True)
    evaluation.add_argument("--image", help="Local Docker image for baseline and all measurements")
    evaluation.add_argument("--transport", type=Path,
                            help="Python device transport, takes CANDIDATE OUTPUT")
    parser.add_argument("--parallel", action="store_true",
                        help="Requires independent NPU allocations")
    parser.add_argument("--privileged", action="store_true",
                        help="Allow privileged Docker containers on a trusted Ascend host")
    args = parser.parse_args(argv)
    if min(args.repeats, args.agent_timeout, args.grade_timeout) < 1:
        parser.error("Repeats and timeouts must be positive")
    if bool(args.reference) != bool(args.transport):
        parser.error("Use --reference together with --transport only")
    return args


def run_pair(args, number):
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.image:
        folder = args.out / "baseline"
        if not folder.exists():
            container_run(args, folder)
        if ((folder / "exit-code").read_text().strip() != "0"
                or (folder / "image-id").read_text().strip() != args.image
                or (folder / "privileged").read_text().strip() != str(args.privileged).lower()):
            raise ValueError("Invalid baseline container")
        args.reference = folder / "result"
    args.frozen = freeze(args)
    args.source = args.out / "source"
    if not args.source.exists():
        import tarfile

        archive = args.out / "base.tar"
        git(args.repo, "archive", "--format=tar", f"--output={archive}", SPEC["revision"],
            "vllm_omni", "pyproject.toml", "README.md", "LICENSE")
        with tarfile.open(archive) as tar:
            tar.extractall(args.source, filter="data")
    if args.parallel:
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            runs = list(pool.map(lambda arm: run_arm(args, arm), ARMS))
    else:
        order = ARMS if number % 2 else ARMS[::-1]
        runs = [run_arm(args, arm) for arm in order]
        runs.sort(key=lambda row: ARMS.index(row["arm"]))
    steps = [step for arm in ARMS
             for step in json.loads((args.out / arm / "steps.json").read_bytes())]
    ids = [step["thread"] for step in steps]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("Missing or reused agent thread")
    graded = [s["result"] for s in steps if "candidate_s" in s["result"]]
    graded.extend(r["final"] for r in runs)
    report = {"plan": args.frozen, "arms": runs, "identifiers": {
        "threads": ids, "containers": [r["container_id"] for r in graded],
        "receipts": [r["ci_sha256"] for r in graded]}}
    check_independent([report])
    if all(r["final"]["quality_passed"] for r in runs):
        report["relative_speedup"] = runs[1]["final"]["speedup"] / runs[0]["final"]["speedup"]
        report["raw_latency_ratio"] = (
            runs[0]["final"]["candidate_s"] / runs[1]["final"]["candidate_s"]
        )
    write(args.out / "comparison.json", report)
    return report


def check_independent(runs):
    for key in ("threads", "containers", "receipts"):
        ids = [item for run in runs for item in run["identifiers"][key]]
        references = set()
        for run in runs:
            plan = run["plan"]
            if key == "containers":
                references.add(plan["baseline_container"])
            elif key == "receipts":
                references.add(plan["reference_files"]["receipt.json"])
        if len(ids) != len(set(ids)) or references.intersection(ids):
            raise ValueError(f"Reused {key} in paired experiment")


def aggregate(runs):
    check_independent(runs)
    trials = []
    for number, run in enumerate(runs, 1):
        for arm in run["arms"]:
            final = arm["final"]
            speedup = final["speedup"] if final["quality_passed"] else None
            trials.append({"task": NAME, "repeat": number, "condition": arm["arm"],
                           "metrics_comparable": True, "benchmark_metrics": {
                               "metrics_schema_version": metrics.POLICY["metrics_schema_version"],
                               "final_speedup": speedup,
                               "step_acceptance_rate": arm["step_acceptance_rate"],
                               "step_coverage": "complete", "token_usage": arm["usage"]}})
    summary = metrics.comparison(trials, [NAME], len(runs), metrics.POLICY, arms=ARMS[::-1])
    fields = summary["tasks"][0]["metrics"]
    benefit = fields["performance_benefit_ratio"]
    return {"pairs": runs, "valid_pairs": benefit["eligible_pairs"],
            "median_relative_speedup": benefit["value"], "metrics": fields}


def main():
    args = parse_args()
    if args.image:
        args.image = subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", args.image], text=True
        ).strip()
    parent = args.out
    if args.repo is None:
        args.repo = fetch_engine(parent)
    runs = []
    for number in range(1, args.repeats + 1):
        if args.repeats > 1:
            args.out = parent / f"repeat-{number:03d}"
        runs.append(run_pair(args, number))
    if args.repeats == 1:
        report = runs[0]
    else:
        report = aggregate(runs)
        write(parent / "comparison.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
