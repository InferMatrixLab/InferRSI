"""Verify all immutable workload and judge inputs before collecting measurements."""

import hashlib
import json
import sys
from pathlib import Path


def check(omni: Path, task: Path):
    pins = json.loads(Path(__file__).with_name("sha256.json").read_text())
    for scope, root in (("omni", omni), ("task", task)):
        for rel, expected in pins[scope].items():
            path = root / rel
            if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Source mismatch for {scope}/{rel}")


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))
