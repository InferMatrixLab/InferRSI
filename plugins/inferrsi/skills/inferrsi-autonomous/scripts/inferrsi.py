"""Run the shared plugin launcher with task-local autonomous orchestration."""

import os
import runpy
from pathlib import Path

if __name__ == "__main__":
    launcher = Path(__file__).resolve().parents[2] / "inferrsi" / "scripts" / "inferrsi.py"
    os.environ["INFERRSI_AGENT_GUIDANCE"] = "1"
    os.environ.setdefault("INFERRSI_AGENT_TRACE", "1")
    runpy.run_path(str(launcher), run_name="__main__")
