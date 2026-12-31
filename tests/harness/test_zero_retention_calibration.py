"""Synthetic regression: zero is a retention policy, not a claimed gain."""
import json

import pytest

from inferrsi.harness.evaluator.project_objectives import review_one_shot_targets


@pytest.mark.parametrize(('comparison', 'threshold', 'attainable', 'expected'), [
    ('reference_then_candidate', 0, 50, 'supported'),
    ('reference_then_candidate', 1, 50, 'indistinguishable_from_baseline'),
    ('reference_then_candidate', 0, 101, 'outside_attainable_range'),
    ('abba', 0, 50, 'indistinguishable_from_baseline'),
])
def test_zero_retention_preserves_real_calibration_noise(
    tmp_path, comparison, threshold, attainable, expected,
):
    settings = {
        'scope': 'synthetic test', 'decision': 'point',
        'measure_command': ['measure'], 'quality_command': ['quality'],
        'quality_benchmark': 'synthetic', 'quality_key': 'correct',
        'warmups': 0, 'repetitions': 2, 'metric_key': 'latency',
        'metric_unit': 'ms', 'direction': 'minimize', 'min_improvement_pct': threshold,
    }
    context = {key: settings[key] for key in (
        'scope', 'decision', 'measure_command', 'quality_command', 'quality_benchmark',
        'quality_key', 'warmups', 'repetitions')}
    context.update(baseline_snapshot='synthetic', device_scope='CPU',
                   comparison=comparison, python='python',
                   evaluation_prefix=[], protocol_files={})
    calibration = {'context': context, 'objectives': {'latency': {
        'metric': 'latency', 'unit': 'ms', 'direction': 'minimize',
        'threshold_type': 'relative_percent', 'method': 'workload_measurement',
        'baseline_samples': [100, 102], 'attainable_value': attainable,
        'calibration_evidence': 'Synthetic controls only',
    }}}
    (tmp_path/'calibration.json').write_text(json.dumps(calibration))
    path = tmp_path/'review.json'
    path.write_text(json.dumps({'calibration': 'calibration.json', 'objectives': {'latency': {
        'source': 'user', 'target': threshold, 'target_reference': 'synthetic retention policy',
    }}}))

    def review():
        return review_one_shot_targets(
            path, {'evaluation_settings': settings, 'frozen_files': {}},
            baseline='synthetic', device_scope='CPU', comparison=comparison,
            python='python', evaluation_prefix=[])

    if expected == 'supported':
        row = review()['objectives']['latency']
        assert row['decision'] == expected
        assert row['baseline_samples'] == [100, 102]
        assert row['observed_noise'] > 0
    else:
        with pytest.raises(ValueError, match=expected):
            review()
