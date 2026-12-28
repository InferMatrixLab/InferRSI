"""Compatibility launcher. Use inferrsi mindie import with --receipt instead."""

import argparse
from pathlib import Path

from inferrsi.apps.integrations.mindie.diagnosis import publish
from inferrsi.apps.integrations.mindie.prediction import COMMAND, REVISION, VERSION, begin, finish

__all__ = ["COMMAND", "REVISION", "VERSION", "begin", "finish", "publish"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path, help="new directory in a trusted local parent")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--invocation", required=True)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--stdout", required=True, type=Path)
    args = parser.parse_args()
    try:
        publish(args.campaign, args.candidate, args.invocation,
                args.capture.read_bytes(), args.stdout.read_bytes())
    except (ValueError, OSError):
        parser.error("capture rejected or campaign unavailable, no new diagnosis published")


if __name__ == "__main__":
    main()
