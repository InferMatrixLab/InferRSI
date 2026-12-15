"""Offline --cpu-prefix that resumes pre-graded steps and observes the real worker."""

import json
import subprocess
import sys
from pathlib import Path


def main():
    seed, *worker = sys.argv[1:]
    print("worker-start", Path.cwd(), flush=True)
    identity = json.loads(Path("run.json").read_text(encoding="utf-8"))
    target = Path("runs/kfc__fake/summary.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    if seed == "truncated":
        target.write_bytes(b'{"steps":')
    else:
        summary = json.loads(Path(seed).read_bytes())
        for field in ("run_id", "plan_sha256", "plugin_sha256"):
            summary[field] = identity[field]
        target.write_text(json.dumps(summary), encoding="utf-8")
    result = subprocess.run(worker, timeout=20)
    print("worker-exit", result.returncode, flush=True)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
