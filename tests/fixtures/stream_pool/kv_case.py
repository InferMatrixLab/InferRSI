import sys
from pathlib import Path
from unittest.mock import patch


def main(candidate, baseline, result, outcome):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import kv_precheck

    if (candidate / "engine.py").read_bytes() == (baseline / "engine.py").read_bytes():
        outcome = "PASS"
    error = TimeoutError if outcome == "timeout" else None
    with patch.object(kv_precheck, "evaluate", side_effect=error,
                      return_value=(outcome, "synthetic observation")):
        return kv_precheck.precheck(candidate, baseline, result)


if __name__ == "__main__":
    sys.exit(main(*map(Path, sys.argv[1:4]), sys.argv[4]))
