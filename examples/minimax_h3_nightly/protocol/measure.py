"""Frozen measurement: one server, both scenarios, one gating ratio.

Writes {result} with:
  gate_ratio   max(e2e_8step / ref_8step, e2e_50step / ref_50step)   (minimize)
  e2e_8step_s, e2e_50step_s  medians of 3 timed runs each
Exit codes: 0 = completed (including a recorded candidate failure), 1 = infrastructure.
"""

import argparse
import json
import os
import sys
from pathlib import Path

# The protocol scripts sit beside their helper. -I (isolated mode) does not add the
# script directory to sys.path, so bind it explicitly and keep isolated runs working.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import h3bench  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--python", default=os.environ.get("H3_PYTHON", "python3"))
    parser.add_argument("--model-root")
    parser.add_argument("--port", type=int, default=int(os.environ.get("H3_PORT", "19700")))
    parser.add_argument("--state-dir", default=os.environ.get("H3_STATE_DIR", ""))
    parser.add_argument("--health-timeout", type=int, default=1800)
    args = parser.parse_args()

    reference_path = h3bench.PROTOCOL / "reference.json"
    if not reference_path.is_file():
        h3bench.fail(f"missing {reference_path}; measure the reference build first")
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    ref = {"8step": reference.get("e2e_8step_s"), "50step": reference.get("e2e_50step_s")}
    if not all(isinstance(v, (int, float)) and v > 0 for v in ref.values()):
        h3bench.fail("reference.json needs positive e2e_8step_s and e2e_50step_s")

    root = h3bench.model_root(args.model_root)
    state = Path(args.state_dir or Path(args.result).parent / "state")
    state.mkdir(parents=True, exist_ok=True)

    server = None
    document = {"scenarios": {}, "reference": ref, "model_root": str(root),
                "project": str(Path(args.project).resolve())}
    try:
        server, effective = h3bench.start_server(
            args.python, Path(args.project), root, args.port,
            state / "server.log", timeout_s=args.health_timeout)
        document["serve_args"] = effective

        for name in ("8step", "50step"):
            document["scenarios"][name] = h3bench.run_scenario(
                args.python, name, args.port, state / "mp4", "candidate")
            record = document["scenarios"][name]
            if record.get("failure") and record["failure"] != "candidate_failure":
                h3bench.fail(f"{name}: client failed with {record.get('returncode')}")
            if record.get("median_s") is None:
                h3bench.fail(f"{name}: no median in the client result")
        failed = [n for n, rec in document["scenarios"].items()
                  if rec.get("failure") == "candidate_failure"]
        if failed:
            h3bench.write_result(args.result, {
                "status": "candidate_failure",
                "reason": "invalid_output_" + ",".join(sorted(failed)),
                "scenarios": document["scenarios"],
            })
            return 0

        ratios = {n: document["scenarios"][n]["median_s"] / ref[n] for n in ref}
        document["normalized"] = ratios
        document["gate_ratio"] = max(ratios.values())
        h3bench.write_result(args.result, document)
        return 0
    finally:
        h3bench.stop_server(server)


if __name__ == "__main__":
    raise SystemExit(main())
