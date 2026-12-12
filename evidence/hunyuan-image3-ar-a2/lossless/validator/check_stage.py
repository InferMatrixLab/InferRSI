"""Exact-output check for one InferRSI run: three indexed pairs, both arms."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "validator"))
from stage_gate import StageGateError, check_token_parity, load_run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="InferRSI run directory (contains baseline/ and candidate/)")
    parser.add_argument("--baseline-rev", default=None)
    parser.add_argument("--candidate-rev", default=None)
    args = parser.parse_args()
    try:
        receipts = load_run(
            args.run_dir,
            require_candidate=True,
            baseline_rev=args.baseline_rev,
            candidate_rev=args.candidate_rev,
        )
        digest = check_token_parity(receipts)
    except StageGateError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    report = {
        "verdict": "PASS",
        "run": Path(args.run_dir).resolve().name,
        "pair_ids": [receipts[("baseline", i)]["pair_id"] for i in (1, 2, 3)],
        "sequence_hash": digest,
    }
    print(json.dumps(report, indent=2))
    print("All eight timed requests and the held-out request match across three indexed pairs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
