"""Frozen measurement: one server, every workload scenario, one gating ratio.

Writes {result} with:
  gate_ratio   max( max_i(r_i), max_i(r_i / cap_i) ),  r_i = e2e_i / reference_i   (minimize)
  e2e_<id>_s   median of 3 timed runs per scenario, plus the normalized values
The first term drives the ladder; the second forbids a single scenario from regressing
past its incumbent cap. With cap_i = 1.0 the second term is inert.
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


def load_reference():
    path = h3bench.PROTOCOL / "reference.json"
    if not path.is_file():
        h3bench.fail(f"missing {path}; measure the reference build first")
    document = json.loads(path.read_text(encoding="utf-8"))
    table = document.get("e2e") or {}
    missing = [name for name in h3bench.scenario_ids()
               if not isinstance(table.get(name), (int, float)) or table[name] <= 0]
    if missing:
        h3bench.fail(f"reference.json needs positive e2e values for {missing}")
    return {name: table[name] for name in h3bench.scenario_ids()}


def load_caps(path):
    """Per-scenario incumbent caps as normalized ratios; absent file means no cap."""
    if not path:
        return {name: 1.0 for name in h3bench.scenario_ids()}
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    caps = {}
    for name in h3bench.scenario_ids():
        value = document.get(name, 1.0)
        if not isinstance(value, (int, float)) or value <= 0:
            h3bench.fail(f"cap for '{name}' must be a positive number")
        caps[name] = float(value)
    return caps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--python", default=os.environ.get("H3_PYTHON", "python3"))
    parser.add_argument("--model-root")
    parser.add_argument("--port", type=int, default=int(os.environ.get("H3_PORT", "19700")))
    parser.add_argument("--state-dir", default=os.environ.get("H3_STATE_DIR", ""))
    parser.add_argument("--caps", default=os.environ.get("H3_CAPS", ""),
                        help="JSON of per-scenario incumbent ratios; 1.0 when absent")
    parser.add_argument("--no-gate", action="store_true",
                        help="write raw medians only; used while producing the reference")
    parser.add_argument("--health-timeout", type=int, default=1800)
    args = parser.parse_args()

    reference = {} if args.no_gate else load_reference()
    caps = {name: 1.0 for name in h3bench.scenario_ids()} if args.no_gate else load_caps(args.caps)
    root = h3bench.model_root(args.model_root)
    state = Path(args.state_dir or Path(args.result).parent / "state")
    state.mkdir(parents=True, exist_ok=True)

    server = None
    document = {"reference": reference, "caps": caps, "model_root": str(root),
                "project": str(Path(args.project).resolve()), "scenarios": {}}
    try:
        server, effective = h3bench.start_server(
            args.python, Path(args.project), root, args.port,
            state / "server.log", timeout_s=args.health_timeout)
        document["serve_args"] = effective

        for name in h3bench.scenario_ids():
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

        if reference:
            ratios = {n: document["scenarios"][n]["median_s"] / reference[n]
                      for n in reference}
            document["normalized"] = ratios
            document["over_cap"] = {n: ratios[n] / caps[n] for n in ratios}
            document["gate_ratio"] = max(list(ratios.values())
                                         + list(document["over_cap"].values()))
        h3bench.write_result(args.result, document)
        return 0
    finally:
        h3bench.stop_server(server)


if __name__ == "__main__":
    raise SystemExit(main())
