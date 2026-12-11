"""Offline Continuous Lane CLI (sibling of tools/parallel_round.py)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    smoke = sub.add_parser("smoke", help="CPU toy campaign proving no-barrier + batch")
    smoke.add_argument("--campaign-dir", type=Path, required=True)
    smoke.add_argument("--budget", type=int, default=6)
    smoke.add_argument("--max-batch-size", type=int, default=8)

    status = sub.add_parser("status", help="Print head/summary for a campaign dir")
    status.add_argument("--campaign-dir", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "smoke":
        from inferrsi.harness.continuous_lane import run_smoke

        summary = run_smoke(args.campaign_dir, budget=args.budget)
        if args.max_batch_size == 1:
            summary.setdefault("smoke_proof", {})["max_batch_size_requested"] = 1
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.command == "status":
        camp = args.campaign_dir
        out = {}
        for name in ("head.json", "summary.json", "smoke_proof.json"):
            path = camp / name
            if path.exists():
                out[name] = json.loads(path.read_text())
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
