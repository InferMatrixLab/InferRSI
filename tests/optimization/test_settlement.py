"""A settlement updates the decision even when neither the best nor the profile changed."""

from dataclasses import replace

from inferrsi.optimization import Observation, Settlement, advise


def test_quality_is_independent_of_measurement_and_selection():
    progress = Settlement(True, True, True, True)
    for evidence, reason, condition in (
        (progress, "advanced", "residual"),
        (replace(progress, fresh_profile=False), "advanced", "current_path"),
        (replace(progress, selected=False), "incumbent_retained", "offsets"),
        (Settlement(False, False, True, False), "quality_failed", "correctness"),
        (Settlement(False, False, False, False), "quality_failed", "correctness"),
        (Settlement(False, None, True, False), "incumbent_retained", "offsets"),
        (Settlement(False, None, False, False), "evidence_gap", "measurement"),
        (Settlement(False, None, False, False, precheck_failed=True), "evidence_gap", "pre_check"),
    ):
        current = Observation((), 2.0, settlement=evidence)
        result = advise(current)
        assert result.reason == reason and result.advice.condition == condition
        assert result.advice.falsifier and result.estimated_saving_seconds is None
        assert advise(replace(current, remaining_seconds=0)) == replace(result, advice=None)
