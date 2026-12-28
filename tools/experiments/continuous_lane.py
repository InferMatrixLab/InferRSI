"""Offline Continuous Lane coordinator (sibling of tools/experiments/parallel_round.py).

Commands: open, claim, narrow, serve, status, drain, cancel, recover.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from inferrsi.apps.workflows.continuous_lane import (
    cancel_ticket,
    claim_ticket,
    drain_merge,
    narrow_ticket,
    open_campaign,
    recover_campaign,
    serve_ticket,
    ticket_status,
)


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    open_cmd = commands.add_parser("open", help="Open campaign from seed tree")
    open_cmd.add_argument("--spec", required=True)
    open_cmd.add_argument("--seed", required=True, type=Path)
    open_cmd.add_argument("--campaign-dir", required=True, type=Path)

    claim_cmd = commands.add_parser("claim", help="Claim a ticket for an idle lane")
    claim_cmd.add_argument("--campaign-dir", required=True, type=Path)
    claim_cmd.add_argument("--lane", required=True)

    narrow_cmd = commands.add_parser(
        "narrow", help="Rewrite ticket globs to changed paths before serve"
    )
    narrow_cmd.add_argument("--campaign-dir", required=True, type=Path)
    narrow_cmd.add_argument("--ticket", required=True)
    narrow_cmd.add_argument("--glob", action="append", dest="globs")

    serve_cmd = commands.add_parser("serve", help="Measure ticket vs claim-bound baseline")
    serve_cmd.add_argument("--campaign-dir", required=True, type=Path)
    serve_cmd.add_argument("--ticket", required=True)

    status_cmd = commands.add_parser("status", help="Ticket status")
    status_cmd.add_argument("--campaign-dir", required=True, type=Path)
    status_cmd.add_argument("--ticket", required=True)

    drain_cmd = commands.add_parser("drain", help="Drain merge queue (receipt then HEAD)")
    drain_cmd.add_argument("--campaign-dir", required=True, type=Path)
    drain_cmd.add_argument("--max-batch-size", type=int, default=None)

    cancel_cmd = commands.add_parser("cancel", help="Cancel before measure_budget_started")
    cancel_cmd.add_argument("--campaign-dir", required=True, type=Path)
    cancel_cmd.add_argument("--ticket", required=True)

    recover_cmd = commands.add_parser(
        "recover", help="Project HEAD from receipts; requeue orphan merging tickets"
    )
    recover_cmd.add_argument("--campaign-dir", required=True, type=Path)

    args = parser.parse_args(argv)
    if args.command == "open":
        result = open_campaign(_load(args.spec), args.seed, args.campaign_dir)
    elif args.command == "claim":
        result = claim_ticket(args.campaign_dir, args.lane)
    elif args.command == "narrow":
        result = narrow_ticket(args.campaign_dir, args.ticket, args.globs)
    elif args.command == "serve":
        result = serve_ticket(args.campaign_dir, args.ticket)
    elif args.command == "status":
        result = ticket_status(args.campaign_dir, args.ticket)
    elif args.command == "drain":
        result = drain_merge(args.campaign_dir, max_batch_size=args.max_batch_size)
    elif args.command == "recover":
        result = recover_campaign(args.campaign_dir)
    else:
        result = cancel_ticket(args.campaign_dir, args.ticket)
    json.dump(result, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
