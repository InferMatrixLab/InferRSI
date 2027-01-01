"""Pre-edit advice uses measured preconditions. No post-edit scores are inputs."""

from dataclasses import replace

import pytest

from inferrsi.optimization import Candidate, Observation, advise

_LOOP = dict(executed=True, editable=True, quality_compatible=True, repeated_calls=True,
             unchanged_inputs=True, unchanged_parameters=True, unchanged_mask=True,
             same_branch=True, no_alias_writes=True, reset_per_invocation=True)
_BATCH = dict(executed=True, editable=True, quality_compatible=True, simultaneously_ready=True,
              serial_backlog=True, shared_limits=True, per_item_options=True,
              output_order_preserved=True, sampling_contract_permits=True)
_REUSE = Candidate("loop_reuse", _LOOP, validation_seconds=10, check_seconds=1)
_PAIR = Candidate("adjacent_batch", _BATCH, validation_seconds=20, check_seconds=2)


def _assess(*candidates, seconds=60, needed=None):
    return advise(Observation(candidates=candidates, remaining_seconds=seconds,
                              required_saving_seconds=needed))


@pytest.mark.parametrize("candidate", [_REUSE, _PAIR])
def test_each_required_condition_has_a_distinct_unknown_and_negative_control(candidate):
    first = _assess(candidate)
    assert first.advice.method == candidate.method and first.advice.kind == "trial"
    assert first.advice.falsifier and first.estimated_saving_seconds is None
    for name in candidate.facts:
        missing = dict(candidate.facts)
        del missing[name]
        uncertain = _assess(replace(candidate, facts=missing))
        assert uncertain.reason == "evidence_gap"
        assert uncertain.advice.kind == "check" and uncertain.advice.condition == name
        assert uncertain == _assess(replace(candidate, facts={**missing, name: None}))
        rejected = _assess(replace(candidate, facts={**missing, name: False}))
        assert rejected.advice is None
        assert rejected.reason == "contradicted"


def test_equal_counts_do_not_show_shared_inputs_or_absence_of_packing():
    facts = dict(executed=True, editable=True, quality_compatible=True, covered=True)
    projection = Candidate("projection", facts, validation_seconds=12, check_seconds=1)
    assert _assess(projection).advice.kind == "check"
    packed = replace(projection, facts={**facts, "already_packed": True})
    assert _assess(packed).advice is None
    known = dict(facts, already_packed=False, shared_input=True, compatible_weights=True)
    assert _assess(replace(projection, facts=known)).advice.kind == "trial"


def test_complete_exclusive_window_can_rule_out_a_trial_but_never_forecast_net_savings():
    narrow = replace(_REUSE, window_seconds=0.217, complete_window=True, other_work_fixed=True)
    result = _assess(narrow, needed=1.500)
    assert result.advice is None and result.reason == "insufficient_window"
    assert result.upper_bound_seconds == 0.217 and result.estimated_saving_seconds is None
    for change in ({"other_work_fixed": False}, {"complete_window": None}):
        unbounded = _assess(replace(narrow, **change), needed=1.500)
        assert unbounded.upper_bound_seconds is None and unbounded.advice.kind == "trial"
    assert _assess(narrow).advice.kind == "trial"
    assert _assess(narrow, needed=0.217).advice.kind == "trial"


def test_check_must_be_able_to_change_the_winner_and_leave_a_full_trial():
    uncertain = replace(_REUSE, facts={**_LOOP, "unchanged_mask": None})
    assert _assess(uncertain, seconds=10).advice is None
    assert _assess(uncertain, seconds=11).advice.kind == "check"
    assert _assess(_PAIR, uncertain).advice.method == "loop_reuse"
    assert _assess(_PAIR, uncertain).advice.condition == "unchanged_mask"
    expensive = replace(uncertain, check_seconds=11)
    assert _assess(expensive, _PAIR).advice.method == "adjacent_batch"
    assert _assess(_REUSE, seconds=9).reason == "budget_exhausted"
    assert _assess(_REUSE, seconds=9).advice is None
    assert _assess(_REUSE, seconds=10).advice.kind == "trial"


def test_rank_direct_evidence_then_cost_and_keep_real_ties():
    assert _assess(_PAIR, _REUSE) == _assess(_REUSE, _PAIR)
    assert _assess(_PAIR, _REUSE).advice.method == "loop_reuse"
    direct = replace(_PAIR, on_critical_path=True)
    assert _assess(direct, _REUSE).advice.method == "adjacent_batch"
    tied = _assess(_PAIR, replace(_REUSE, validation_seconds=20))
    assert set(tied.priority) == {"loop_reuse", "adjacent_batch"}
    assert tied.advice is None
    assert _assess(_PAIR, replace(_REUSE, on_critical_path=False)).advice == (
        _assess(_PAIR).advice
    )


@pytest.mark.parametrize("value", [True, -1, float("nan"), float("inf"), "1"])
def test_bad_costs_cannot_qualify_a_trial(value):
    with pytest.raises(ValueError):
        _assess(replace(_REUSE, validation_seconds=value))


def test_a_failed_check_must_leave_budget_for_the_feasible_alternative():
    risky = replace(_REUSE, facts={**_LOOP, "no_alias_writes": None},
                    check_seconds=40, on_critical_path=True)
    direct = replace(_PAIR, validation_seconds=15)
    assert _assess(direct, risky, seconds=50).advice.method == direct.method
    assert _assess(risky, direct, seconds=50).advice.method == direct.method
    check = replace(risky, check_seconds=4)
    assert _assess(check, direct, seconds=18).advice.method == direct.method
    assert _assess(check, direct, seconds=19).advice.condition == "no_alias_writes"
    assert _assess(risky, direct, seconds=200).advice.method == direct.method


def test_zero_space_and_repeated_entries_do_not_manufacture_trials_or_ties():
    empty = replace(_REUSE, window_seconds=0, complete_window=True, other_work_fixed=True)
    assert _assess(empty).advice is None
    assert _assess(empty).reason == "insufficient_window"
    assert _assess(_REUSE, _REUSE) == _assess(_REUSE)
    with pytest.raises(ValueError):
        _assess(_REUSE, replace(_REUSE, facts={**_LOOP, "unchanged_mask": False}))


def test_evidence_and_tradeoffs_are_available_even_for_rejected_directions():
    excluded = replace(_PAIR, facts={**_BATCH, "shared_limits": False})
    result = _assess(excluded, _REUSE)
    assert result.advice.method == _REUSE.method
    assert {entry.method: entry.blocker for entry in result.considered} == {
        "adjacent_batch": "shared_limits", "loop_reuse": None,
    }
    assert result.priority_basis and "validation" in result.priority_basis
    assert "no_alias_writes" in next(
        record for record in result.considered if record.method == _REUSE.method
    ).confirmed


def test_the_same_method_at_different_sites_cannot_be_collapsed():
    observed = dict(_LOOP)
    valid = Candidate("loop_reuse", observed, 10, site="block.2")
    observed["same_branch"] = False
    invalid = Candidate("loop_reuse", observed, 10, site="block.1")
    assert _assess(valid, invalid).advice.site == "block.2"
    assert _assess(valid, invalid) == _assess(invalid, valid)
    projection = Candidate("projection", dict(executed=True, editable=True,
                           quality_compatible=True, already_packed=False, shared_input=True,
                           covered=True, compatible_weights=True), 10)
    assert _assess(projection).considered[0].confirmed["already_packed"] is False


def test_decimal_costs_preserve_boundary_and_prefer_the_ready_trial():
    unknown = replace(_REUSE, facts={**_LOOP, "unchanged_inputs": None},
                      validation_seconds=0.2, check_seconds=0.1)
    assert _assess(unknown, seconds=0.3).advice.kind == "check"
    uncertain = replace(unknown, validation_seconds=0.7)
    direct = replace(_PAIR, validation_seconds=0.8)
    assert _assess(uncertain, direct).advice.kind == "trial"


def test_tied_sites_keep_both_locations_and_leave_the_choice_to_the_agent():
    result = _assess(*(replace(_REUSE, site=tag) for tag in ("a", "b")),
                     replace(_REUSE, site="c", validation_seconds=11))
    assert result.reason == "tie" and result.advice is None
    assert result.priority == ("loop_reuse",)
    assert [row.site for row in result.considered if row.preferred] == ["a", "b"]


@pytest.mark.parametrize("second", [False, None])
def test_a_second_site_cannot_turn_missing_evidence_into_impossibility(second):
    unpriced = replace(_REUSE, facts={**_LOOP, "unchanged_mask": None},
                       check_seconds=None, site="first")
    other = replace(unpriced, facts={**_LOOP, "unchanged_mask": second}, site="second")
    result = _assess(unpriced, other)
    assert result.reason == "evidence_gap" and result.advice is None
    assert not any(item.preferred for item in result.considered)
    assert result.considered[0].missing == ("unchanged_mask",)
    assert result.considered[1].reason == ("contradicted" if second is False else "evidence_gap")
