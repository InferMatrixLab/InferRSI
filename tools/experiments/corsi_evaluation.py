"""Migration notice. Never infer a fresh attempt from a legacy multi-candidate directory."""

import sys


def main():
    print(
        "Use inferrsi corsi evaluate --state ABSOLUTE_NEW_PATH --answer FILE --context LABEL "
        "for a new candidate. Keep existing runs with their original checkout for recovery. "
        "See docs/examples/corsi-evaluation.md.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
