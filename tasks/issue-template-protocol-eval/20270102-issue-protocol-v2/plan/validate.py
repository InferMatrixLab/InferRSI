"""Offline integrity checks for the frozen Issue #2120 Phase 3 bundle.

This validator is read-only. It deliberately refuses to turn missing model runs into
scores, so a partial bundle remains INCONCLUSIVE.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_STRATA = {'ordinary': 18, 'handoff': 6, 'closed_stale': 6, 'campaign': 6}
EXPECTED_ARMS = {'baseline', 'candidate'}
REPEATS = {1, 2, 3}


def load_json(relative: str):
    return json.loads((ROOT / relative).read_text())


def main() -> int:
    protocol = load_json('plan/protocol.json')
    case_plan = load_json('plan/case_plan.json')
    answer_key = load_json('plan/answer_key.json')
    cases = {p.stem: json.loads(p.read_text()) for p in (ROOT / 'cases').glob('*.json')}
    assert protocol['run_id'] == case_plan['run_id'] == answer_key['run_id']
    assert len(cases) == 36
    assert case_plan['scheduled_rows'] == 216
    assert {entry['case_id'] for entry in case_plan['cases']} == set(cases)
    assert {entry['case_id'] for entry in answer_key['cases']} == set(cases)
    assert {entry['stratum'] for entry in case_plan['cases']} == set(EXPECTED_STRATA)
    for stratum, expected in EXPECTED_STRATA.items():
        assert sum(c['stratum'] == stratum for c in cases.values()) == expected
    assert {c['kind'] for c in cases.values() if c['stratum'] == 'ordinary'} == {
        'task', 'bug', 'rfc', 'tracking', 'acceptance', 'docs'
    }
    anchors = {c['architecture_anchor'] for c in cases.values() if c['stratum'] == 'ordinary'}
    assert {'none', *[f'A{i}' for i in range(1, 10)]} <= anchors
    claim_cases = [c for c in cases.values() if c['expected']['correct_next_action'] == 'claim']
    claim_k = len(claim_cases) * protocol['freeze']['repeats_per_arm']
    assert claim_k >= 12
    assert case_plan['claim_eligible_observations_K'] == claim_k
    assert all(c['expected']['claim_eligible'] for c in claim_cases)
    assert all(c['expected']['claim_eligible'] == (c['expected']['correct_next_action'] == 'claim') for c in cases.values())
    assert claim_k == case_plan['claim_eligible_observations_K']

    raw = [json.loads(line) for line in (ROOT / 'results/raw_observations.jsonl').read_text().splitlines() if line]
    adjudication = [json.loads(line) for line in (ROOT / 'results/adjudication.jsonl').read_text().splitlines() if line]
    assert len(raw) == len(adjudication) == 216
    expected_rows = {(case_id, arm, repeat) for case_id in cases for arm in EXPECTED_ARMS for repeat in REPEATS}
    actual_rows = {(row['case_id'], row['arm'], row['repeat']) for row in raw}
    assert actual_rows == expected_rows
    assert all(row['status'] == 'INCONCLUSIVE' and row['runner_status'] == 'not_run' for row in raw)
    assert all(row['status'] == 'pending_execution' for row in adjudication)
    assert all(row['scorer_a'] is None and row['scorer_b'] is None for row in adjudication)
    for case in cases.values():
        if case['stratum'] == 'ordinary':
            assert set(case['payload']['section_values']) == {'Scope', 'Design', 'Evaluation', 'Acceptance'}
            assert case['expected']['section_values'] == case['payload']['section_values']
        if case['stratum'] == 'campaign':
            assert case['payload']['evidence_paths'] == case['expected']['campaign_evidence_paths']
            assert 'valid_fixture' not in case['payload']
            if case['case_id'] == 'campaign-invalid-verdict':
                assert case['payload']['verdict'] not in {'PASS', 'FAIL', 'INCONCLUSIVE'}
                assert case['expected']['valid_fixture'] is False

    bootstrap = load_json('plan/bootstrap_indices.json')
    assert bootstrap['replicates'] == 10000
    for stratum, count in EXPECTED_STRATA.items():
        samples = bootstrap['indices'][stratum]
        assert len(samples) == 10000
        assert all(len(sample) == count and all(0 <= index < count for index in sample) for sample in samples)

    checksums = (ROOT / 'plan/SHA256SUMS').read_text().splitlines()
    for line in checksums:
        digest, relative = line.split('  ', 1)
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest, relative
    print('validated 36 cases, 216 raw rows, 216 adjudication rows and 40,000 bootstrap samples')
    print('verdict: INCONCLUSIVE (no model rows were executed)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
