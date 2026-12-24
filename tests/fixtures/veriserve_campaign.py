import argparse
import json
import math
from pathlib import Path

from inferrsi.benchmark.validators import veriserve


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    trial = subparsers.add_parser("trial")
    trial.add_argument("--trace", required=True)
    trial.add_argument("--metric", type=float, required=True)
    trial.add_argument("--output", required=True)
    validate = subparsers.add_parser("validate-run")
    validate.add_argument("--baseline", required=True)
    validate.add_argument("--candidate", required=True)
    validate.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.action == "trial":
        if not math.isfinite(args.metric) or args.metric <= 0:
            raise ValueError("synthetic metric must be finite and positive")
        receipt = veriserve.observe(args.trace)
        receipt["metrics"] = {"latency_ms": args.metric}
        receipt["synthetic"] = True
        _write(args.output, receipt)
        return 0 if receipt["receipt_valid"] else 2
    output = Path(args.output).resolve()
    run_dir = output.parent.parent
    pair = veriserve.validate_pair(
        args.baseline,
        args.candidate,
        run_dir / "baseline/trial-001/result.json",
        run_dir / "candidate/trial-001/result.json",
    )
    _write(output, pair)
    return 0 if pair["receipts_valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
