"""CPU-only regression tests for the Hunyuan AR evidence checks."""

import importlib.util
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

CAMPAIGN = Path(__file__).resolve().parents[2] / "trace/evidence/hunyuan-image3-ar-a2"
CLI = CAMPAIGN / "validator/validate_stage.py"
spec = importlib.util.spec_from_file_location("hunyuan_gate", CLI.with_name("stage_gate.py"))
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)
PINS = json.loads((CAMPAIGN / "plan/runs.json").read_text(encoding="utf-8"))
RUN = next(iter(PINS))
FIRST = RUN + "/candidate/trial-001/"


@pytest.fixture
def files():
    tokens = {f"{i:064x}": list(range(32)) for i in range(8)}
    row = {
        "token_ids": tokens,
        "round_tokens": [deepcopy(tokens) for _ in range(5)],
        "held_out_token_ids": {"f" * 64: list(range(32))},
    }
    records = {f"{RUN}/anchor-{i}.json": deepcopy(row) for i in (1, 2)}
    for arm, duration in (("baseline", 8), ("candidate", 4)):
        snap = {"head": PINS[RUN][arm], "available": True, "dirty": False}
        for i in range(1, 4):
            name = f"{RUN}/{arm}/trial-{i:03d}/"
            speed = 256 / duration
            records[name + "result.json"] = dict(
                deepcopy(row), samples=[speed] * 3, output_tps=speed
            )
            records[name + "source.json"] = {
                "side": arm,
                "before": snap.copy(),
                "after": snap.copy(),
            }
            records[name + "rounds.log"] = "".join(
                f"round={j} requests=8 duration={duration:.4f}\n" for j in range(5)
            )
    return records


def replay(files, pins=PINS):
    return gate.evaluate(RUN, pins, files.get, files.get)


def test_rates_are_derived_from_logged_time(files):
    reported = 256 / 4.00004
    row = files[FIRST + "result.json"]
    row.update(output_tps=reported, samples=[reported] * 3)
    report, observed = replay(files)
    assert report["meets_rate_gate"] and report["token_exact"]
    assert report["qualification"] == "INCONCLUSIVE" and not report["qualified"]
    assert len(observed) == 6 and report["gain_pct"] == 100
    assert observed[FIRST.rstrip("/")]["logged_tokens_per_second"] == 64 != reported


@pytest.mark.parametrize("which", ["before", "after"])
@pytest.mark.parametrize("field,value", [("head", "a" * 40), ("dirty", True), ("available", False)])
def test_drift_or_unavailable_snapshot(files, which, field, value):
    files[FIRST + "source.json"][which][field] = value
    with pytest.raises(gate.StageGateError):
        replay(files)


def test_pins_are_mandatory(files):
    with pytest.raises(gate.StageGateError):
        replay(files, {})
    with pytest.raises(gate.StageGateError):
        replay(files, {RUN: {"baseline": PINS[RUN]["baseline"]}})


def test_copied_digest_cannot_mask_different_tokens(files):
    row = files[FIRST + "result.json"]
    row["sequence_hash"] = gate.sequence_fingerprint(row)
    row["held_out_token_ids"]["f" * 64][0] += 1
    with pytest.raises(gate.StageGateError, match="digest"):
        replay(files)
    del row["sequence_hash"]
    with pytest.raises(gate.StageGateError, match="token mismatch"):
        replay(files)


@pytest.mark.parametrize("field", ["token_ids", "round_tokens", "held_out_token_ids", "samples"])
def test_digest_only_or_missing_fields(files, field):
    row = files[FIRST + "result.json"]
    row["sequence_hash"] = gate.sequence_fingerprint(row)
    del row[field]
    with pytest.raises(gate.StageGateError):
        replay(files)


def test_baseline_only(files):
    with pytest.raises(gate.StageGateError):
        replay({k: v for k, v in files.items() if "/candidate/" not in k})


@pytest.mark.parametrize("invalid", [None, True, float("nan"), float("inf"), -1, 0, 63])
def test_sample_must_match_the_timed_batch(files, invalid):
    files[FIRST + "result.json"]["samples"][1] = invalid
    with pytest.raises(gate.StageGateError):
        replay(files)


@pytest.mark.parametrize("log", ["", "bad", "round=0 requests=8 duration=0.0000\n" * 5])
def test_invalid_timing(files, log):
    files[FIRST + "rounds.log"] = log
    with pytest.raises(gate.StageGateError):
        replay(files)


@pytest.mark.parametrize(
    "baseline,candidate",
    [
        ([40] * 3, [40.2] * 3),  # Half a percent
        ([40] * 3, [40.6] * 3),  # Above the Issue minimum, below the recorded R19 minimum
        ([40, 41, 42], [44, 40, 50]),  # One losing pair
        ([40, 41, 44], [41, 44, 45]),  # Gain below the spread
    ],
)
def test_frozen_rate_gate(baseline, candidate):
    assert not gate.full_stage_verdict(baseline, candidate)["meets_rate_gate"]


@pytest.mark.parametrize("value", ["0", "NaN", "-1", "inf"])
def test_threshold_cannot_be_overridden(tmp_path, value):
    proc = subprocess.run(
        [
            sys.executable,
            str(CLI),
            "--archive",
            "unused",
            "--output",
            str(tmp_path / "out"),
            "--min-improvement-pct",
            value,
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2 and "unrecognized arguments" in proc.stderr


def test_wrong_archive_fails_before_replay(tmp_path):
    path = tmp_path / "bad.tar.gz"
    path.write_bytes(b"invalid")
    output = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, str(CLI), "--archive", str(path), "--output", str(output)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1 and "Invalid replay" in proc.stderr
    assert not output.exists() and "Traceback" not in proc.stderr
