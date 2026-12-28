"""Frozen measurement: one server, every workload scenario, one gating ratio.

Writes {result} with:
  gate_ratio   max_i(r_i / cap_i),  r_i = e2e_i / reference_i   (minimize)
  e2e_<id>_s   median of 3 timed runs per scenario, plus the normalized values
Each scenario is measured against its own incumbent cap, so the worst scenario decides.
With cap_i = 1.0 the cap is the reference itself: anything slower is rejected.

A scenario past its cap is an eligibility decision, not a term in the ratio. The result
then carries status candidate_failure: the harness records FAIL for a candidate and an
incomparable baseline on the baseline side, instead of comparing a penalized number.
Exit codes: 0 = completed (including a recorded rejection), 1 = infrastructure.
"""

import argparse
import json
import math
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
    declared = set(h3bench.scenario_ids())
    extra = sorted(name for name in table if name not in declared)
    if extra:
        h3bench.fail(f"reference.json carries scenarios {extra} that workload.json no longer "
                     "declares; re-run setup_reference.sh")
    missing = [name for name in declared
               if type(table.get(name)) not in (int, float)
               or not math.isfinite(table[name]) or table[name] <= 0]
    if missing:
        h3bench.fail(f"reference.json needs finite positive e2e values for {missing}")
    return document


def reference_identity(root):
    """What a reference is bound to: host, workload, checkpoint revision and device UUIDs."""
    return {
        "host": h3bench.host_name(),
        "workload_sha256": h3bench.workload_sha256(),
        "model_revision": h3bench.model_revision(root),
        "devices": h3bench.device_uuids(),
    }


def verify_reference(document, root):
    """Refuse a reference produced for another host or another workload."""
    keys = ("host", "workload_sha256", "model_revision", "devices")
    recorded = {key: document.get(key) for key in keys}
    missing = [key for key, value in recorded.items() if not value]
    if missing:
        h3bench.fail(f"reference.json lacks provenance fields {missing}; "
                     "re-run setup_reference.sh")
    current = reference_identity(root)
    mismatched = [key for key, value in recorded.items() if value != current[key]]
    if mismatched:
        details = "; ".join(f"{key}: reference={recorded[key]!r} current={current[key]!r}"
                            for key in mismatched)
        h3bench.fail(f"reference provenance mismatch ({details}); "
                     "re-run setup_reference.sh on this machine")


def load_caps(path):
    """Per-scenario incumbent caps as normalized ratios; absent file means no cap."""
    if not path:
        return {name: 1.0 for name in h3bench.scenario_ids()}
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    caps = {}
    for name in h3bench.scenario_ids():
        value = document.get(name, 1.0)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            h3bench.fail(f"cap for '{name}' must be a finite positive number")
        # A cap above 1.0 says the incumbent is slower than the reference. Clamp it: the
        # reference is the weakest allowed limit, so a slow incumbent cannot loosen the gate.
        caps[name] = min(float(value), 1.0)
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

    reference_document = {} if args.no_gate else load_reference()
    reference = reference_document.get("e2e", {})
    caps = None if args.no_gate else load_caps(args.caps)
    root = h3bench.model_root(args.model_root)
    if reference:
        verify_reference(reference_document, root)
    state = Path(args.state_dir or Path(args.result).parent / "state")
    state.mkdir(parents=True, exist_ok=True)

    server = None
    document = {"reference": reference, "model_root": str(root),
                "project": str(Path(args.project).resolve()), "scenarios": {}}
    if caps is not None:
        document["caps"] = caps
    try:
        server, effective = h3bench.start_server(
            args.python, Path(args.project), root, args.port,
            state / "server.log", timeout_s=args.health_timeout)
        document["serve_args"] = effective

        for name in h3bench.scenario_ids():
            document["scenarios"][name] = h3bench.run_scenario(
                args.python, name, args.port, state / "mp4", "candidate")
            record = document["scenarios"][name]
            failure = record.get("failure")
            # A known candidate failure is a result, not infrastructure. Check it before the
            # median, which is absent exactly when the client rejected the output.
            if failure == "candidate_failure":
                continue
            if failure:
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
            # The comparison ratio keeps its unpenalized value. A cap is an eligibility
            # decision, so it must not move the number that the baseline is compared with.
            document["gate_ratio"] = max(document["over_cap"].values())
            violations = sorted(n for n, value in document["over_cap"].items() if value > 1.0)
            if violations:
                document["violations"] = violations
                h3bench.write_result(args.result, {
                    **document,
                    "status": "candidate_failure",
                    "reason": "cap_exceeded_" + ",".join(violations),
                })
                return 0
        h3bench.write_result(args.result, document)
        return 0
    finally:
        h3bench.stop_server(server)


if __name__ == "__main__":
    raise SystemExit(main())
