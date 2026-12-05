import argparse
import json

from .veriserve_observer import check_descriptor


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--require-engine", action="store_true")
    args = parser.parse_args(argv)
    try:
        records, outcome = check_descriptor.read_input(args.input)
        result = check_descriptor.audit(
            records,
            outcome=outcome,
            require_engine=args.require_engine,
        )
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        reason = type(exc).__name__ if isinstance(exc, OSError) else f"{type(exc).__name__}: {exc}"
        result = {
            "protocol": "descriptor-capture",
            "capture_version": 1,
            "closed": False,
            "descriptor_verdict": "INCONCLUSIVE_MISSING_CAPTURE",
            "partial_verdict": None,
            "error_code": "MISSING_OR_INVALID_CAPTURE",
            "error": reason[:512],
            "first_error_seq": None,
            "require_engine": args.require_engine,
        }
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
