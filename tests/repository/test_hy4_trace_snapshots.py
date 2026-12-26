"""Verify the redacted Hy4-Flash-FP8 Arm C and Arm D Case Trace snapshots."""

import json

import pytest
from jsonschema import Draft202012Validator

from inferrsi.apps.views.task_profile import project
from tools.evidence.case_catalog import REVIEWED_SNAPSHOTS, reviewed_snapshot
from tools.evidence.trace_view import ROOT, build

SCHEMA = json.loads((ROOT / "trace/case_trace.schema.json").read_bytes())
VALIDATOR = Draft202012Validator(SCHEMA)
PRIVATE_SENTINELS = (
    "/workspace/",
    "/data/",
    "/home/",
    "/Users/",
    "/tmp/",
    "127.0.0.1",
    "localhost",
)


def test_catalog_includes_reviewed_hy4_arm_c_and_arm_d_snapshots():
    review = build(ROOT)
    by_id = {case["case_id"]: case for case in review["cases"]}
    arm_c = by_id["hy4_flash_fp8_l20x_inferrsi_codex"]
    arm_d = by_id["hy4_flash_fp8_l20x_inferrsi_gemini4_neon"]

    for case in (arm_c, arm_d):
        VALIDATOR.validate(case)
        assert case["source"] == "exploratory"
        assert case["allowed_use"] == "review_only"
        assert case["eligible_for_evolver"] is False
        assert case["split"] is None
        assert case["verification"] == "reported_snapshot"
        assert case["verdict"] is None
        assert case["profile"] == project(case["profile"])
        blob = json.dumps(case)
        assert not any(token in blob for token in PRIVATE_SENTINELS)

    assert arm_c["extensions"]["inferrsi_cli_calls"] == 1
    assert arm_c["extensions"]["inferrsi_finds"] == 0
    assert arm_c["extensions"]["host_hidden_replay"]["capacity"] == 23
    assert len(arm_c["controls"]) == 4
    assert any(a["attempt_id"] == "final-n24-miss" and a["performance_verdict"] == "FAIL"
               for a in arm_c["attempts"])
    assert any(a["attempt_id"] == "round-10-R10" and a["quality_verdict"] == "FAIL"
               for a in arm_c["attempts"])

    assert arm_d["extensions"]["inferrsi_cli_calls"] == 6
    assert arm_d["extensions"]["inferrsi_finds"] == 3
    assert arm_d["extensions"]["inferrsi_skill_reads"] == 2
    assert arm_d["extensions"]["host_hidden_replay"]["capacity"] == 78
    assert len(arm_d["search_path"]["retrievals"]) == 6
    assert any(a["attempt_id"] == "round-1-R1" and a["quality_verdict"] == "FAIL"
               for a in arm_d["attempts"])


@pytest.mark.parametrize("case_id", sorted(REVIEWED_SNAPSHOTS))
def test_reviewed_snapshot_rejects_tampering_and_bad_declarations(tmp_path, case_id):
    folder = tmp_path / "trace" / case_id
    folder.mkdir(parents=True)
    (folder / "case_trace.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Unreviewed"):
        reviewed_snapshot(tmp_path, {"case_id": case_id, "artifacts": ["case_trace.json"]})
    with pytest.raises(ValueError, match="Expected a reviewed"):
        reviewed_snapshot(tmp_path, {"case_id": case_id, "artifacts": ["other.json"]})
    with pytest.raises(ValueError, match="Expected a reviewed"):
        reviewed_snapshot(tmp_path, {"case_id": "unknown_case", "artifacts": ["case_trace.json"]})
