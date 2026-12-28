"""File-only MindIE prediction actions, separate from knowledge grants."""

import os
from pathlib import Path


def add_prediction_actions(actions):
    request = actions.add_parser("request", help="Write a fresh, pinned prediction request")
    request.add_argument("--candidate", required=True)
    request.add_argument("--output", required=True, type=Path, help="new request file")
    bind = actions.add_parser("bind", help="Bind a caller's exit code and stdout to a request")
    bind.add_argument("--request", required=True, type=Path)
    bind.add_argument("--returncode", required=True, type=int)
    bind.add_argument("--output", required=True, type=Path, help="new receipt file")
    publish = actions.add_parser("import", help="Publish a caller's diagnosis or an offline sample")
    publish.add_argument("--sample", action="store_true", help="use an illustrative sample")
    publish.add_argument("--campaign", type=Path, help="new directory under a trusted local parent")
    for action in (bind, publish):
        action.add_argument("--candidate", required=action is bind, help="expected candidate ID")
        action.add_argument("--invocation", required=action is bind, help="invocation ID")
        action.add_argument("--stdout", required=action is bind, type=Path, help="raw stdout")
    publish.add_argument("--receipt", type=Path, help="file from bind")


def _write_new(path, data):
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def prediction_action(args):
    from inferrsi.contracts.json_v1 import decode

    from ..integrations.mindie import prediction

    if args.mindie_action == "request":
        data = prediction.new_request(args.candidate)
        _write_new(args.output, data)
        return {"schema_version": 1, **decode(data)}
    if args.mindie_action == "bind":
        data = prediction.bind(args.candidate, args.invocation, args.request.read_bytes(),
                               args.returncode, args.stdout.read_bytes())
        _write_new(args.output, data)
        return {"schema_version": 1, **decode(data)["receipt"]}

    from ..integrations.mindie.diagnosis import publish

    fields = (args.candidate, args.invocation, args.receipt, args.stdout)
    if args.sample:
        if any(field is not None for field in fields):
            raise ValueError("--sample cannot be combined with caller input")
        return publish(args.campaign, *prediction.sample())
    if any(field is None for field in fields):
        raise ValueError("provide --sample or --candidate, --invocation, --receipt and --stdout")
    return publish(args.campaign, args.candidate, args.invocation,
                   args.receipt.read_bytes(), args.stdout.read_bytes())
