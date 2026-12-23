"""Installed CO-RSI commands. Import the optional upstream only for evaluation."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path


def add_parser(commands):
    group = commands.add_parser("corsi", help="Evaluate or verify a CO-RSI CPU candidate")
    actions = group.add_subparsers(dest="corsi_action", required=True)
    run = actions.add_parser("evaluate", help="Evaluate one candidate or recover its publication")
    check = actions.add_parser("verify", help="Read original records without running CO-RSI")
    for action in (run, check):
        action.add_argument("--state", type=Path, required=True, help="Absolute per-candidate path")
    run.add_argument("--answer", type=Path, required=True, help="File containing candidate bytes")
    run.add_argument("--context", required=True, help="Snapshot context label")
    check.add_argument("--expected", type=Path, required=True, help="Frozen expected.json")
    check.add_argument("--receipt", type=Path, required=True, help="Original v1 receipt.json")


def dispatch(args):
    from inferrsi.contracts.json_v1 import decode
    from inferrsi.harness.api import PublicError

    from ..integrations.corsi import cpu, evaluator, installation

    checking = args.corsi_action == "verify"
    state = args.state
    answer = None
    try:
        if not state.is_absolute():
            raise ValueError("--state requires an absolute path")
        state = state.resolve()
        with redirect_stdout(sys.stderr):
            if checking:
                result = evaluator.verify(
                    state, decode(args.expected.read_bytes()), decode(args.receipt.read_bytes()),
                )
            else:
                if not args.context.strip():
                    raise ValueError("context must be nonempty")
                answer = args.answer.read_bytes()
                result = evaluator.run(state, answer, context=args.context)
        code = 3 if result["status"] == "failed" else 0
    except (PublicError, ImportError, OSError, LookupError, ValueError, TypeError,
            RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        result = {"schema_version": 1, "state": str(state)}
        code = 2
        if checking:
            result["status"] = "rejected"
        elif answer is not None and state.exists():
            code = 4
            result.update(status="unconfirmed", **cpu.references(state / "host"))
            print("Keep this state. Inspect its original request before recovery.", file=sys.stderr)
        else:
            result["status"] = "not_run"
        if not checking and isinstance(exc, ImportError):
            print(installation.REPAIR, file=sys.stderr)
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))
    return code
