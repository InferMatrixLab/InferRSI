"""Exercise the public synchronous service lifecycle with a single CPU candidate."""

import argparse
import json
import runpy
import subprocess
import sys
import uuid
from collections import Counter
from pathlib import Path

from inferrsi.harness.manager import (
    BaselineSession,
    DiagnoseSession,
    EvaluateSessionRound,
    StartProjectSession,
    WaitSession,
    run_session,
)
from inferrsi.harness.manager.stream_pool.synchronous import run_one
from inferrsi.harness.records.artifact_primitives import sha256
from inferrsi.harness.records.stream_pool.candidates import root_chains
from inferrsi.knowledge.atomic.ranking_policy import managed_ranking_policy

if __package__:
    from . import task
else:
    import task

HERE = Path(__file__).resolve().parent


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _git(project, *args):
    return subprocess.check_output(
        ["git", "-C", str(project), "-c", "user.name=CPU example",
         "-c", "user.email=example@example.invalid", "-c", "commit.gpgsign=false", *args],
        text=True,
    ).strip()


def _collect(evidence, name, request):
    path = evidence / f"{name}.request.json"
    _write(path, request)
    command = [sys.executable, "-m", "inferrsi", "stream-pool", "collect", "--request", str(path)]
    process = subprocess.run(command, capture_output=True, timeout=60)
    (evidence / f"{name}.stdout.json").write_bytes(process.stdout)
    (evidence / f"{name}.stderr").write_bytes(process.stderr)
    _write(evidence / f"{name}.process.json", {"argv": command, "exit_code": process.returncode})
    return process.returncode, json.loads(process.stdout)


def execute(root, *, case="normal", other_roots=(), pool_id=None, calibrate=None):
    """Create private inputs, then retain public replies separately from the pool journal."""
    if case not in ("normal", "lost-reply", "rejected"):
        raise ValueError("Unknown CPU case")
    root = Path(root).absolute()
    planned = root_chains(root, other_roots, planned=True)
    root.mkdir(parents=True, mode=0o700)
    created = root_chains(root, other_roots)
    if created[1:] != planned[1:] or created[0][-len(planned[0]):] != planned[0]:
        raise ValueError("Case ancestry changed during creation")
    profile = task.load(HERE / "profile.json", root / "host-input")
    setup = runpy.run_path(str(HERE.parent / "external_service_cpu/prepare.py"))
    work = setup["prepare"](root / "cpu", with_calibration=False)
    # Only the planning samples vary. The Manager validates both the target and its binding.
    if calibrate is None:
        calibrate = setup["calibrate"]
    target_review = calibrate(work, work / "protocol")
    project, session = work / "project", work / "session"
    pool, evidence = root / "pool", root / "evidence"
    pool.mkdir()
    evidence.mkdir()
    counts = Counter()
    pool_id = uuid.uuid4().hex if pool_id is None else pool_id

    def run(request):
        name = type(request).__name__
        counts[name] += 1
        reply = run_session(
            request, ranking_policy_for=managed_ranking_policy, assess_packaged=None,
        )
        _write(evidence / f"{name}-{counts[name]}.json", reply)
        if isinstance(request, EvaluateSessionRound) and case == "lost-reply":
            raise ConnectionError("Injected loss after native submission")
        return reply

    def collect(request):
        counts["collect"] += 1
        return _collect(evidence, "bound", request)

    run(StartProjectSession(
        session=session, repo=project, include=["config.json"], protocol=work / "protocol",
        target_review=target_review, instructions=work / "TASK.md",
        evaluation_config=work / "evaluation.json", rounds=1, max_minutes=3,
        evaluation_timeout_seconds=30, final_reserve_seconds=15,
        condition="CPU example integration only", knowledge="off",
        python=getattr(sys, "_base_executable", sys.executable),
    ))
    baseline = run(BaselineSession(session=session))
    if baseline["state"] != "active":
        raise RuntimeError("CPU baseline did not settle; inspect the retained public response")
    observed = work / "observed.txt"
    observed.write_text("CPU integer sum-squares integration; no model claim.", encoding="utf-8")
    run(DiagnoseSession(session=session, bottleneck="integer loop", evidence=observed))
    baseline_revision = _git(project, "rev-parse", "HEAD")
    config = project / "config.json"
    values = json.loads(config.read_bytes())
    values.update(label="B", algorithm="formula", allow=case != "rejected")
    _write(config, values)
    _git(project, "commit", "-qm", "Use the equivalent integer formula", "--", "config.json")

    # The order patch is an input reference only. The service executes the CPU Git revision.
    identity = {
        "manifest_id": sha256(root / "host-input/profile.json"),
        "source_revision": profile["revision"],
        "candidate_id": "order", "baseline_revision": baseline_revision,
        "revision": _git(project, "rev-parse", "HEAD"),
        "protocol_id": json.loads((work / "evaluation.json").read_bytes())["protocol_id"],
        "pool_id": pool_id, "slot_id": "A", "slot_generation": 1,
        "operation_id": uuid.uuid4().hex, "reference_epoch": baseline["reference_epoch"],
    }
    _write(evidence / "input.json", identity)

    def deliver():
        return run_one(pool, session, project, identity,
                       other_roots=(root / "host-input", *other_roots),
                       run=run, collect=collect)

    settled = deliver()
    first = counts.copy()
    if deliver() != settled or counts != first or counts["EvaluateSessionRound"] != 1:
        raise RuntimeError("Repeated delivery changed the native lifecycle")

    report = {"case": case, "result": settled, "calls": dict(counts), "replay_identical": True}
    _write(root / "report.json", report)
    if case == "rejected":
        if (settled["verdict"] != "FAIL" or settled["native_selected"]
                or settled.get("service") != "not_performed" or settled["status"] != "settled"):
            raise RuntimeError("Expected a retained native rejection")
        return report
    if (settled["status"] != "settled" or not settled["native_selected"]
            or settled["reply_lost"] != (case == "lost-reply")
            or counts["collect"] != 1 or counts["WaitSession"] != 1):
        raise RuntimeError("Unexpected settlement; inspect report.json and public evidence")

    # This separate negative control does not participate in the operation's accounting.
    missing = json.loads((evidence / "bound.request.json").read_bytes())
    missing["requests"][0]["attempt_id"] = "never-submitted"
    code, index = _collect(evidence, "missing", missing)
    if code != 2 or index["sessions"][0]["status"] != "pending":
        raise RuntimeError("An uncommitted attempt must remain pending")
    try:
        run(WaitSession(session=session, until="settled", attempt="never-submitted", timeout=1))
    except ValueError as error:
        if "Unknown attempt_id" not in str(error):
            raise
        report["negative_control"] = {"exit_code": code, "status": "pending", "wait": str(error)}
    else:
        raise RuntimeError("The native wait accepted an unknown attempt")
    _write(root / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="New private case directory")
    parser.add_argument("--case", choices=("normal", "lost-reply", "rejected"), default="normal")
    parser.add_argument("--exclude-root", type=Path, action="append", default=[],
                        help="Repeat for every existing fixture, admission, work and session root")
    args = parser.parse_args()
    print(json.dumps(execute(args.root, case=args.case, other_roots=tuple(args.exclude_root))))
