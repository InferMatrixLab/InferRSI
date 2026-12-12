"""Campaign full-stage verdict for one InferRSI run.

Requires an explicit run directory, three indexed baseline/candidate pairs,
token parity, every paired delta positive, and median gain above
max(1%, baseline peak-to-peak spread). A zero-threshold CLI PASS is not
this verdict.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from stage_gate import StageGateError, full_stage_verdict, load_run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="InferRSI run directory (contains baseline/ and candidate/)")
    parser.add_argument("--baseline-rev", default=None)
    parser.add_argument("--candidate-rev", default=None)
    parser.add_argument("--min-improvement-pct", type=float, default=1.0)
    args = parser.parse_args()
    try:
        receipts = load_run(
            args.run_dir,
            require_candidate=True,
            baseline_rev=args.baseline_rev,
            candidate_rev=args.candidate_rev,
        )
        report = full_stage_verdict(receipts, min_improvement_pct=args.min_improvement_pct)
    except StageGateError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
