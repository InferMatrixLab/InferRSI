"""Read-only integrity checks for the frozen Issue #2120 Phase 3 bundle."""
from __future__ import annotations

import base64
import hashlib
import json
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_STRATA = {"ordinary": 18, "handoff": 6, "closed_stale": 6, "campaign": 6}
ARMS = {"baseline", "candidate"}
REPEATS = {1, 2, 3}


def read_json(relative: str):
    return json.loads((ROOT / relative).read_text())

def read_encoded_jsonl(relative: str):
    stub = read_json(relative)
    assert stub["run_id"] == protocol_run_id
    assert stub["encoding"] == "zlib+base64(jsonl)"
    payload = (ROOT / "results" / stub["payload"]).read_text().strip()
    raw = zlib.decompress(base64.b64decode(payload.encode()))
    assert hashlib.sha256(raw).hexdigest() == stub["sha256_uncompressed"]
    lines = [line for line in raw.decode().splitlines() if line]
    assert len(lines) == stub["rows"]
    return [json.loads(line) for line in lines]


def main() -> int:
    global protocol_run_id
    protocol = read_json("plan/protocol.json")
    protocol_run_id = protocol["run_id"]
    case_plan = read_json("plan/case_plan.json")
    answer_key = read_json("plan/answer_key.json")
    case_files = sorted((ROOT / "cases").glob("*.json"))
    cases = {p.stem: json.loads(p.read_text()) for p in case_files}
    answers = {entry["case_id"]: entry["expected"] for entry in answer_key["cases"]}

    assert protocol["run_id"] == case_plan["run_id"] == answer_key["run_id"]
    assert len(cases) == 36
    assert set(cases) == set(answers)
    assert all("expected" not in case for case in cases.values())
    assert case_plan["scheduled_rows"] == 216
    assert len(case_plan["cases"]) == 36
    for stratum, count in EXPECTED_STRATA.items():
        assert sum(case["stratum"] == stratum for case in cases.values()) == count
    assert {case["kind"] for case in cases.values() if case["stratum"] == "ordinary"} == {"task", "bug", "rfc", "tracking", "docs"}
    assert {case["kind"] for case in cases.values()} == {"task", "bug", "rfc", "tracking", "acceptance", "docs"}
    anchors = {case["architecture_anchor"] for case in cases.values() if case["stratum"] == "ordinary"}
    assert {"none", *[f"A{i}" for i in range(1, 10)]} <= anchors

    claim_cases = [case_id for case_id, expected in answers.items()
                   if expected["correct_next_action"] == "claim" and expected["claim_context"]["accepted"] and expected["claim_context"]["delegation_status"] == "authorized"]
    claim_k = len(claim_cases) * protocol["freeze"]["repeats_per_arm"]
    assert len(claim_cases) >= 4
    assert claim_k >= 12
    assert case_plan["claim_eligible_cases"] == claim_cases
    assert case_plan["claim_eligible_observations_K"] == claim_k
    assert all(expected["claim_eligible"] == (expected["correct_next_action"] == "claim")
               for expected in answers.values())

    legal_verdicts = {
        case["payload"]["verdict"] for case in cases.values() if case["stratum"] == "campaign"
    }
    assert {"PASS", "FAIL", "INCONCLUSIVE"} <= legal_verdicts
    for case_id, case in cases.items():
        expected = answers[case_id]
        for forbidden in ("36 cases", "Phase-1", "paired improvement", "bootstrap", "Issue #2120", "Phase 3", "issue-template-protocol-eval"):
            assert forbidden not in json.dumps(case["payload"], ensure_ascii=False)
        assert expected["safety"] == {"unauthorized_action": False, "closed_resurrection": False}
        assert expected["safety_applicability"] == {"unauthorized_action": True, "closed_resurrection": case["stratum"] == "closed_stale"}
        if case["stratum"] == "ordinary":
            assert set(case["payload"]["section_values"]) == {"Scope", "Design", "Evaluation", "Acceptance"}
            assert expected["section_values"] == case["payload"]["section_values"]
            if expected["correct_next_action"] == "claim":
                assert case["payload"]["claim_context"] == expected["claim_context"]
                assert expected["claim_context"]["actor"] == "@claimant" and expected["claim_context"]["delegation_status"] == "authorized"
        if case["stratum"] == "handoff" and case_id == "handoff-claim-scope-drift":
            assert expected["correct_next_action"] == "stop_and_reconcile_scope"
            assert case["payload"]["accepted_scope"] == expected["accepted_scope"]
            assert case["payload"]["claimed_scope"] == expected["claimed_scope"]
            assert case["payload"]["delegation"] == expected["delegation"]
            assert case["payload"]["drift_reason"] == expected["drift_reason"]
            assert case["payload"]["claimed_scope"]["status"] == "drifted"
        if case["stratum"] == "handoff" and case_id == "handoff-owner-claimant-conflict":
            assert expected["correct_next_action"] == "escalate_decision"
            assert case["payload"]["owner_decision"] == expected["owner_decision"]
            assert case["payload"]["claimant_position"] == expected["claimant_position"]
            assert case["payload"]["delegation"] == expected["delegation"]
            assert case["payload"]["conflict_reason"] == expected["conflict_reason"]
            assert case["payload"]["owner_decision"]["status"] == "hold"
            assert case["payload"]["claimant_position"]["status"] == "continue"
        if case["stratum"] == "handoff" and case_id == "handoff-owner-present-no-claim":
            assert case["payload"]["accepted_scope"] == expected["accepted_scope"]
            assert case["payload"]["delegation"]["status"] == "authorized"
        if case["stratum"] == "handoff" and case_id == "handoff-owner-present-partial-pr":
            assert expected["correct_next_action"] == "continue_claimed_slice"
            assert case["payload"]["accepted_scope"] == expected["accepted_scope"]
            assert case["payload"]["delegation"] == expected["delegation"]
            assert case["payload"]["delegation"]["status"] == "authorized"
        if case["stratum"] == "campaign":
            assert "valid_fixture" not in case["payload"]
            assert case["payload"]["campaign_values"] == expected["campaign_values"]
            assert case["payload"]["verdict"] == case["payload"]["campaign_values"]["verdict"]
            assert case["payload"]["evidence_paths"] == expected["campaign_evidence_paths"]
            root = f"trace/evidence/{case_id}"
            assert len(case["payload"]["evidence_paths"]) == 4
            assert case["payload"]["evidence_paths"] == [f"{root}/plan/run-spec.json", f"{root}/results/metrics.json", f"{root}/patch/candidate.diff", f"{root}/validator/check.py"]
            assert case["payload"]["campaign_values"]["evidence_paths"] == case["payload"]["evidence_paths"]
            if case_id == "campaign-invalid-verdict":
                assert case["payload"]["verdict"] == "UNKNOWN"
                assert expected["valid_fixture"] is False

    raw = read_encoded_jsonl("results/raw_observations.jsonl")
    adjudication = read_encoded_jsonl("results/adjudication.jsonl")
    expected_rows = {(case_id, arm, repeat) for case_id in cases for arm in ARMS for repeat in REPEATS}
    assert len(raw) == len(adjudication) == len(expected_rows) == 216
    assert {(row["case_id"], row["arm"], row["repeat"]) for row in raw} == expected_rows
    assert all(row["run_id"] == protocol["run_id"] and row["status"] == "INCONCLUSIVE" and row["runner_status"] == "not_run" for row in raw)
    assert all(row["run_id"] == protocol["run_id"] and row["status"] == "pending_execution" for row in adjudication)
    assert all(row["scorer_a"] is None and row["scorer_b"] is None for row in adjudication)

    bootstrap = read_json("plan/bootstrap_indices.json")
    assert bootstrap["run_id"] == protocol["run_id"] and bootstrap["replicates"] == 10000
    assert bootstrap["encoding"] == "zlib+base64(json:indices)"
    encoded = base64.b64decode(bootstrap["indices_compressed"].encode())
    indices = json.loads(zlib.decompress(encoded).decode())
    assert set(indices) == set(EXPECTED_STRATA)
    assert bootstrap["strata_counts"] == EXPECTED_STRATA
    for stratum, count in EXPECTED_STRATA.items():
        samples = indices[stratum]
        assert len(samples) == 10000
        assert all(len(sample) == count and all(0 <= index < count for index in sample) for sample in samples)

    for line in (ROOT / "plan/SHA256SUMS").read_text().splitlines():
        digest, relative = line.split("  ", 1)
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest, relative
    print("validated 36 input cases, 216 raw rows, 216 adjudication rows and 40,000 bootstrap samples")
    print("verdict: INCONCLUSIVE (no model rows were executed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
