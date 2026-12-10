"""python -m tools.continuous_lane  (from repo root) or python tools/continuous_lane"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow `from continuous_lane...` style when executed as a script directory.
_HERE = Path(__file__).resolve().parent
_TOOLS = _HERE.parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

from continuous_lane.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
