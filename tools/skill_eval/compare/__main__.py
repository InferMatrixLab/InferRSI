"""CLI for frozen comparison plans and local handoffs."""

import argparse
import json
from pathlib import Path

from tools.skill_eval.compare import core, local


def main():
    parser = argparse.ArgumentParser(description="Configured skill addition/update comparison")
    parser.add_argument("mode", choices=("prepare", "execute", "report"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--authorize", help="Explicit execution authorization: frozen plan SHA-256")
    handoff = parser.add_mutually_exclusive_group()
    handoff.add_argument("--stage-local", type=Path, help="Export one author-run workspace")
    handoff.add_argument("--capture-local", type=Path, help="Capture one author-run workspace")
    parser.add_argument("--submission", type=Path, help="Author logs and execution.json directory")
    parser.add_argument("--task-id")
    parser.add_argument("--condition", choices=core.ROLES)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument(
        "--current-head", help="Reviewer-checked current PR head; not fetched by CLI"
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if args.mode == "prepare":
        if args.config is None or args.repo is None:
            parser.error("prepare requires --config and --repo")
        digest = core.prepare(args.config.resolve(), args.repo.resolve(), output)
        print(json.dumps({"plan_sha256": digest}))
    elif args.mode == "execute":
        if args.authorize is None:
            parser.error("execute requires --authorize <frozen-plan-sha256>")
        if args.stage_local or args.capture_local:
            if not args.task_id or not args.condition or not args.current_head:
                parser.error("Local handoff requires --task-id, --condition, --current-head")
            common = (output, args.authorize, args.task_id, args.condition, args.repeat)
            if args.stage_local:
                result = local.stage(*common, args.stage_local.resolve(), args.current_head)
            else:
                if args.submission is None:
                    parser.error("Capture requires --submission with author logs")
                result = local.capture(
                    *common,
                    args.capture_local.resolve(),
                    args.current_head,
                    args.submission.resolve(),
                )
            print(json.dumps(result))
        else:
            core.execute(output, args.authorize)
    else:
        core.report(output)


if __name__ == "__main__":
    main()
