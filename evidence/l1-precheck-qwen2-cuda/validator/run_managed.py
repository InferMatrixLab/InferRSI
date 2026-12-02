"""Exercise a real managed CUDA gate; downstream measurement is outside this fixture."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from inferrsi.harness.executor import assess_packaged_task
from inferrsi.harness.manager import (
    DiagnoseSession,
    EvaluateSessionRound,
    StartProjectSession,
    run_session,
)
from inferrsi.knowledge.ranking_policy import managed_ranking_policy


def run(request):
    return run_session(
        request, ranking_policy_for=managed_ranking_policy, assess_packaged=assess_packaged_task
    )


def main(assets, work, case):
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("The manager must start outside the scheduler reservation")
    work.mkdir(parents=True)
    repo = work / "repo"
    shutil.copytree(assets / "baseline", repo)
    protocol = work / "protocol"
    protocol.mkdir()
    instructions = protocol / "README.md"
    instructions.write_text("Observe the managed pre-check decision on the selected Qwen2 entry.\n")
    stop = protocol / "unavailable_downstream.py"
    stop.write_text("raise SystemExit('Downstream benchmark is outside the CUDA gate fixture')\n")
    command = '"{python}" "{protocol}/unavailable_downstream.py" "{candidate}" "{result}"'
    session = work / "session"
    run(
        StartProjectSession(
            session=session,
            repo=repo,
            include=["kernels", "models"],
            protocol=protocol,
            instructions=instructions,
            rounds=1,
            max_minutes=10,
            evaluation_timeout_seconds=240,
            final_reserve_seconds=30,
            condition="qwen2-runtime-gate",
            comparison="abba",
            measure_command=command,
            quality_command=command,
            metric_key="latency",
            metric_unit="ms",
            quality_key="passed",
            quality_benchmark="FP64-RMSNorm",
            scope="op",
            direction="minimize",
            min_improvement_pct=0,
            repetitions=2,
            warmups=0,
            candidate_pre_check="l1",
            l1_probe_timeout_seconds=160,
            l1_probe_manifest=assets / "manifest.json",
        )
    )
    run(
        DiagnoseSession(
            session=session,
            bottleneck="Qwen2 input RMSNorm",
            evidence=assets / "op_shape_corpus.json",
        )
    )
    probe = "L1_A" if case == "precision_failure" else "L1_B"
    target = json.loads((assets / "adapter.json").read_bytes())["entries"][probe]
    shutil.copyfile(assets / case / target, repo / target)
    result = run(
        EvaluateSessionRound(
            session=session, candidate=repo, hypothesis=f"Qwen2 {probe} {case} control"
        )
    )
    record = result["latest_observation"]
    directory = session / record["path"]
    device = session / ".private" / f"l1-device-{record['attempt_id']}" / "result.json"
    receipt = json.loads((directory / "l1-finished.json").read_bytes())
    output = {
        "path": "managed_python",
        "case": case,
        "probe": probe,
        "candidate_pre_check": "l1",
        "public_report": json.loads((directory / "pre_check_report.json").read_bytes()),
        "completed_rounds": result["completed_rounds"],
        "downstream_accepted": (directory / "runtime-accepted.json").exists(),
        "runtime_finished": (directory / "runtime-finished.json").exists(),
        "downstream_scope": "unavailable_by_design",
        "cleanup_verified": receipt["cleanup_verified"],
        "evidence": json.loads(device.read_bytes())["evidence"],
    }
    (work / "managed.json").write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    evidence = output["evidence"]
    if case == "precision_failure" and (
        output["public_report"]["verdict"] != "FAIL"
        or output["downstream_accepted"]
        or evidence.get("device_executed") is not True
        or evidence.get("precision_ok") is not False
    ):
        sys.exit("Managed negative control failed to block the candidate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--case", choices=["precision_failure", "identity"], default="precision_failure"
    )
    options = parser.parse_args()
    main(options.assets.resolve(), options.output.resolve(), options.case)
