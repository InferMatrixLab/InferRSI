"""Synthetic coverage for the Hunyuan AR full-stage checkers."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CAMPAIGN = Path(__file__).resolve().parents[2] / "trace/evidence/hunyuan-image3-ar-a2"
CHECK = CAMPAIGN / "lossless/validator/check_stage.py"
VALIDATE = CAMPAIGN / "validator/validate_stage.py"

spec = importlib.util.spec_from_file_location(
    "hunyuan_stage_gate", CAMPAIGN / "validator/stage_gate.py"
)
stage_gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage_gate)

TOKENS = {f"p{i}": list(range(32)) for i in range(8)}
HELD = {"held": list(range(32))}


def _write_trial(
    root: Path, arm: str, trial: str, tps: float, *, tokens=None, rev: str = "abc"
) -> None:
    trial_dir = root / arm / trial
    trial_dir.mkdir(parents=True, exist_ok=True)
    ids = tokens if tokens is not None else TOKENS
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "output_tps": tps,
                "samples": [tps, tps, tps],
                "token_ids": ids,
                "round_tokens": [ids] * 5,
                "held_out_token_ids": HELD,
            }
        ),
        encoding="utf-8",
    )
    (trial_dir / "source.json").write_text(
        json.dumps({"before": {"head": rev}, "after": {"head": rev}}),
        encoding="utf-8",
    )


def _write_run(root: Path, baseline, candidate, name="20260101T000000Z-deadbeef") -> Path:
    run = root / name
    for i, tps in enumerate(baseline, start=1):
        _write_trial(run, "baseline", f"trial-00{i}", tps, rev="base")
    for i, tps in enumerate(candidate, start=1):
        _write_trial(run, "candidate", f"trial-00{i}", tps, rev="cand")
    return run


class StageGateTests(unittest.TestCase):
    def test_check_stage_rejects_baseline_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "20260101T000000Z-onlybase"
            for i in range(1, 4):
                _write_trial(run, "baseline", f"trial-00{i}", 40.0 + i)
            proc = subprocess.run(
                [sys.executable, str(CHECK), str(run)], capture_output=True, text=True
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("missing candidate/trial-001/result.json", proc.stderr)

    def test_validate_stage_rejects_one_losing_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = _write_run(Path(tmp), baseline=[40.0, 41.0, 42.0], candidate=[44.0, 40.0, 50.0])
            receipts = stage_gate.load_run(run)
            report = stage_gate.full_stage_verdict(receipts)
            self.assertEqual(report["verdict"], "FAIL")
            self.assertTrue(any("non-positive" in reason for reason in report["reasons"]))
            proc = subprocess.run(
                [sys.executable, str(VALIDATE), str(run)], capture_output=True, text=True
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(json.loads(proc.stdout)["verdict"], "FAIL")

    def test_validate_stage_passes_three_positive_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = _write_run(Path(tmp), baseline=[40.0, 40.5, 41.0], candidate=[44.0, 45.0, 46.0])
            proc = subprocess.run(
                [
                    sys.executable,
                    str(VALIDATE),
                    str(run),
                    "--baseline-rev",
                    "base",
                    "--candidate-rev",
                    "cand",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertEqual(report["verdict"], "PASS")
            self.assertEqual(
                report["pair_ids"],
                [
                    "20260101T000000Z-deadbeef/pair-1",
                    "20260101T000000Z-deadbeef/pair-2",
                    "20260101T000000Z-deadbeef/pair-3",
                ],
            )

    def test_parent_directory_is_not_a_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_run(Path(tmp), baseline=[40, 40, 40], candidate=[50, 50, 50])
            with self.assertRaises(stage_gate.StageGateError):
                stage_gate.load_run(tmp)


if __name__ == "__main__":
    unittest.main()
