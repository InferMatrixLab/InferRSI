"""Exercise the controlled-input timing validator with synthetic traces."""

import json
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

VALIDATOR = (
    Path(__file__).resolve().parents[2]
    / "evidence/dsv41-flash-ascend950-history-20261126/validator"
)
RUNS = (
    "F093.1",
    "F093.2",
    "F095.1",
    "F098.1",
    "F099.1",
    "F099.2",
    "F099.3",
    "F099.4",
    "F102.1",
    "F103.1",
)


@pytest.mark.parametrize("last_run", ["F103.1", "F099.5", "F099.6"])
@pytest.mark.parametrize("changed", [False, True])
def test_dsv41_timing_run_ids(tmp_path, monkeypatch, last_run, changed):
    monkeypatch.syspath_prepend(str(VALIDATOR))
    with patch.dict(sys.modules):
        sys.modules.pop("recompute", None)
        check = runpy.run_path(str(VALIDATOR / "check_controls.py"))["check_timing"]

    timing = {"observations": 128, "ttft_p50_s": 1, "tpot_p50_ms": 1000, "tpot_p95_ms": 1000}
    index = {"perf-" + run: {"timing": timing} for run in RUNS}
    for pool in ("F099.5", "F099.6"):
        index["perf-" + pool] = {"timing": {**timing, "observations": 256}}

    path = tmp_path / "perf/load.jsonl"
    path.parent.mkdir()
    with path.open("w", encoding="utf-8") as f:
        for run in (*RUNS[:-1], last_run):
            bad = changed and run == last_run
            sample = dict(
                run=run,
                finish_reason="length",
                output_tokens=64,
                ttft_s=99 if bad else 1,
                elapsed_s=729 if bad else 64,
            )
            for i in range(128):
                f.write(json.dumps({**sample, "i": i}) + "\n")

    if last_run != "F103.1":
        with pytest.raises(ValueError, match="timing run IDs"):
            check(tmp_path, index)
    elif changed:
        with pytest.raises(ValueError, match="F103.1 ttft_p50_s"):
            check(tmp_path, index)
    else:
        check(tmp_path, index)
