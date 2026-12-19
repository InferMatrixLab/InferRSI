"""Direction-selection policy rules. Thresholds here are configuration values, not gates."""

import json
import math
import random

import pytest

from inferrsi.harness.manager import _direction_policy as policy_module

MECHANISMS = [{"id": "reuse", "skills": ["host-overhead-optimization"]},
              {"id": "fusion", "skills": []},
              {"id": "rope", "skills": []}]
IDS = ["reuse", "fusion", "rope"]
NO_EXPOSURE = {"initialization": 0, "score_based": 0, "singleton": 0}


def _document(**changes):
    document = {"schema_version": 1, "id": "ucb", "mechanisms": MECHANISMS, "alpha": 1.0,
                "plateau": {"window": 3, "epsilon": 0.01}, "attempt_cap": 8}
    return {**document, **changes}


def _frozen(**changes):
    return policy_module.freeze(policy_module.validate(_document(**changes)))


def _state(score=1.0, diagnosis="diagnosis-1"):
    return {"state": "active", "diagnoses": [{"id": diagnosis}] if diagnosis else [],
            "rounds": [], "pending": None, "best": {"sha256": "incumbent", "score": score}}


def _ties(state, number, diagnosis="diagnosis-1"):
    return policy_module.binding(state, number, diagnosis)


def _record(number, mechanism, status="completed", outcome="not_better_than_best", before=1.0,
            score=1.0, epoch=0, kind="score_based", available=IDS, receipt=None):
    return {"kind": "round", "path": f"rounds/round-{number:02d}",
            "assessment": {"status": status, "score": score},
            "selection": {"outcome": outcome, "best_score_before": before},
            "best_after": {"score": score if outcome == "adopted" else before},
            policy_module.STATE_KEY: {"receipt": receipt or f"direction-{number:03d}",
                                      "epoch": epoch, "mechanism_id": mechanism, "kind": kind,
                                      "available": list(available),
                                      "excluded": [item for item in IDS if item not in available]}}


def _pulls(means, count=8):
    """Pull `count` times; every pull of a mechanism yields its fixed mean reward."""
    policy = _frozen()
    direction = policy_module.initial(policy, _state(), policy_module.ACTIVE)
    chosen = []
    for _ in range(count):
        direction = policy_module.sync(direction, policy, _ties(_state(), len(chosen) + 1))
        mechanism = direction["receipt"]["mechanism_id"]
        chosen.append(mechanism)
        direction["receipt"] = None
        direction["attempts"] += 1
        policy_module.attribute(direction, mechanism, means[mechanism])
    return direction, chosen


def test_configuration_rejects_unknown_fields_and_unaccepted_policies():
    assert policy_module.validate(_document())["alpha"] == 1.0
    assert policy_module.validate(_document())["mechanisms"] is not MECHANISMS
    invalid = [
        {**_document(), "seed": 1},
        {**_document(), "notes": "extra field"},
        {key: value for key, value in _document().items() if key != "alpha"},
        # The comparison arms of the device pilot and a selectable round-robin are not
        # accepted in this slice.
        *({**_document(), "id": name} for name in ("uniform", "agent", "round_robin")),
        _document(id="epsilon-greedy"),
        {**_document(), "schema_version": True},
        {**_document(), "mechanisms": []},
        {**_document(), "mechanisms": [MECHANISMS[0], MECHANISMS[0]]},
        {**_document(), "mechanisms": [{"id": "Reuse", "skills": []}]},
        {**_document(), "mechanisms": [{"id": "reuse", "skills": ["a", "a"]}]},
        {**_document(), "mechanisms": [{"id": "reuse", "skills": [1]}]},
        {**_document(), "plateau": {"window": 0, "epsilon": 0.01}},
        {**_document(), "plateau": {"window": 3}},
        {**_document(), "plateau": {"window": 3, "epsilon": 1}},
        {**_document(), "attempt_cap": 0},
        {**_document(), "attempt_cap": 2.0},
        {**_document(), "alpha": 0},
        {**_document(), "alpha": True},
        _document(alpha=1.79e308),
        _document(alpha=10**350),
        _document(plateau={"window": 3, "epsilon": 10**350}),
    ]
    for document in invalid:
        with pytest.raises(ValueError):
            policy_module.validate(document)


def test_read_validates_a_regular_bounded_file(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(_document()), encoding="utf-8")
    assert policy_module.read(path)["id"] == "ucb"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        policy_module.read(path)
    path.write_text("{" + " " * 65536, encoding="utf-8")
    with pytest.raises(ValueError):
        policy_module.read(path)
    with pytest.raises(ValueError):
        policy_module.read(tmp_path / "missing.json")
    with pytest.raises(ValueError):
        policy_module.read(tmp_path)


def test_frozen_receipt_detects_a_changed_plan():
    receipt = _frozen()
    plan = {policy_module.POLICY_KEY: receipt}
    assert policy_module.frozen(plan) == receipt
    assert policy_module.frozen({}) is None
    for changed in ({**receipt, "alpha": 0.5}, {**receipt, "attempt_cap": 20},
                    {**receipt, "version": 2}, {**receipt, "extra": 1}, "ucb", [receipt]):
        with pytest.raises(ValueError, match="Frozen direction policy changed"):
            policy_module.frozen({policy_module.POLICY_KEY: changed})


def test_untried_arms_initialize_in_declaration_order_then_scores_decide():
    direction, chosen = _pulls({"reuse": 0.10, "fusion": 0.02, "rope": 0.0})
    # With alpha = 1 the confidence bonus dwarfs rewards on a latency scale, so the
    # sequence stays the round-robin order and the pull counts are [3, 3, 2].
    assert chosen == ["reuse", "fusion", "rope", "reuse", "fusion", "rope", "reuse", "fusion"]
    assert [arm["pulls"] for arm in direction["arms"].values()] == [3, 3, 2]


def test_exploration_scale_decides_whether_the_bonus_or_the_mean_leads():
    direction, chosen = _pulls({"reuse": 0.30, "fusion": 0.0, "rope": 0.0})
    assert chosen == ["reuse", "fusion", "rope", "reuse", "fusion", "rope", "reuse", "reuse"]
    assert [arm["pulls"] for arm in direction["arms"].values()] == [4, 2, 2]
    policy = _frozen(alpha=0.05)
    state = _state()
    direction = policy_module.initial(policy, state, policy_module.ACTIVE)
    direction["attempts"] = 3
    for mechanism, value in zip(IDS, (0.10, 0.02, 0.0)):
        policy_module.attribute(direction, mechanism, value)
    receipt = policy_module.sync(direction, policy, _ties(state, 4))["receipt"]
    bonus = 0.05 * math.sqrt(2 * math.log(4))
    assert receipt["kind"] == "score_based" and receipt["mechanism_id"] == "reuse"
    assert receipt["scores"] == pytest.approx(
        {"reuse": 0.10 + bonus, "fusion": 0.02 + bonus, "rope": bonus})


def test_equal_scores_break_ties_in_declaration_order():
    policy = _frozen(alpha=0.5)
    direction = policy_module.initial(policy, _state(), policy_module.ACTIVE)
    for mechanism in IDS:
        policy_module.attribute(direction, mechanism, 0.0)
    decision = policy_module.decide(policy, direction, 4, _ties(_state(), 4))
    assert decision["kind"] == "score_based" and decision["mechanism_id"] == "reuse"
    assert decision["availability"] == "all_declared"


def test_selection_stream_is_reproducible_and_scoped_to_seed_epoch_and_round():
    draws = [policy_module.selection_stream(7, 0, number).randrange(3) for number in range(1, 25)]
    again = [policy_module.selection_stream(7, 0, number).randrange(3) for number in range(1, 25)]
    assert draws == again and set(draws) <= {0, 1, 2} and len(set(draws)) == 3
    assert [policy_module.selection_stream(7, 1, number).randrange(3)
            for number in range(1, 25)] != draws
    assert [policy_module.selection_stream(8, 0, number).randrange(3)
            for number in range(1, 25)] != draws


def test_a_singleton_available_set_needs_no_choice():
    single = policy_module.freeze(policy_module.validate(
        _document(mechanisms=[{"id": "reuse", "skills": []}])))
    direction = policy_module.initial(single, _state(), policy_module.ACTIVE)
    receipt = policy_module.sync(direction, single, _ties(_state(), 1))["receipt"]
    # One declared mechanism is selected without ranking anything.
    assert receipt["kind"] == "singleton" and receipt["mechanism_id"] == "reuse"
    assert receipt["available"] == ["reuse"] and receipt["skills"] == {"reuse": []}


def test_only_an_admitted_attempt_is_an_exposure():
    # Exposures are read from the retained attempts alone: a decision that was never
    # admitted, or was spent on an exclusion, leaves no record and counts for nothing.
    state = _state()
    assert policy_module.exposures(state) == NO_EXPOSURE
    state["rounds"] = [_record(1, "reuse", kind="singleton", available=["reuse"]),
                       _record(2, "reuse", kind="singleton", available=["reuse"])]
    assert policy_module.exposures(state) == {**NO_EXPOSURE, "singleton": 2}
    # An in-flight or unrun attempt counts, with the kind of the decision that admitted it.
    state["pending"] = {key: value for key, value in _record(3, "fusion").items()
                        if key not in ("assessment", "selection")}
    state["unrun_attempts"] = [
        {**_record(4, "rope", kind="initialization", receipt="direction-004"),
         "assessment": {"status": "not_started", "score": None}}]
    assert policy_module.exposures(state) == {
        **NO_EXPOSURE, "singleton": 2, "score_based": 1, "initialization": 1}


def test_the_round_robin_diagnostic_follows_the_observed_available_sets():
    order = {name: index for index, name in enumerate(IDS)}
    pulls = {"reuse": 2, "fusion": 1}
    assert policy_module.round_robin(IDS, pulls, order) == "rope"
    assert policy_module.round_robin(["reuse", "fusion"], pulls, order) == "fusion"
    assert policy_module.round_robin(IDS, {"rope": 3}, order) == "reuse"
    assert policy_module.round_robin(["fusion", "rope"], {}, order) == "fusion"


def test_plateau_compares_the_incumbent_before_the_window_with_the_current_best():
    policy = _frozen()
    flat = [_record(1, "reuse", before=1.5, score=1.5),
            _record(2, "fusion", outcome="adopted", before=1.5, score=1.5104),
            _record(3, "rope", status="candidate_failure", before=1.5104, score=None)]
    hit = policy_module.plateau(policy, flat, "maximize")
    # The hit keeps its comparison base and divisor: (1.5104 - 1.5) / 1.5104.
    assert hit == {"round": 3, "window": 3, "improvement": pytest.approx(1 - 1.5 / 1.5104),
                   "epsilon": 0.01, "incumbent_before_window": 1.5, "best": 1.5104,
                   "denominator": 1.5104}
    # The incumbent before the window supplies the denominator, not the session start:
    # measured from 1.0 the same history would look like a 33% gain.
    history = [_record(1, "reuse", outcome="adopted", before=1.0, score=1.5), *flat]
    hit = policy_module.plateau(policy, history, "maximize")
    assert hit["round"] == 4 and hit["improvement"] == pytest.approx(1 - 1.5 / 1.5104)
    assert policy_module.plateau(policy, history[:3], "maximize") is None
    # Inconclusive and interrupted rounds are neither window members nor window extensions.
    skipped = [*flat[:2], _record(3, "reuse", status="infrastructure_failure", score=None),
               _record(4, "reuse", status="interrupted", score=None), flat[2]]
    assert policy_module.plateau(policy, skipped, "maximize")["round"] == 5
    assert policy_module.plateau(policy, skipped[:-1], "maximize") is None
    uncertain = _record(3, "reuse", before=1.5104, score=1.5104)
    uncertain["assessment"]["verdict"] = "INCONCLUSIVE"
    assert policy_module.plateau(policy, [*flat[:2], uncertain], "maximize") is None
    assert policy_module.plateau(policy, flat + flat, "maximize")["round"] == 3
    flat[-1]["reference_epoch"] = 1
    assert policy_module.plateau(policy, flat, "maximize") is None
    slower = [_record(1, "reuse", outcome="adopted", before=100.0, score=80.0),
              _record(2, "fusion", before=80.0, score=80.0),
              _record(3, "rope", before=80.0, score=80.0),
              _record(4, "reuse", before=80.0, score=80.0)]
    assert policy_module.plateau(policy, slower, "minimize") == {
        "round": 4, "window": 3, "improvement": 0.0, "epsilon": 0.01,
        "incumbent_before_window": 80.0, "best": 80.0, "denominator": 80.0}
    # A minimize gain divides by the incumbent before the window, a maximize one by the new best.
    slower[-1] = _record(4, "reuse", outcome="adopted", before=80.0, score=79.5)
    faster = policy_module.plateau(policy, slower, "minimize")
    assert faster["improvement"] == pytest.approx(1 - 79.5 / 80) and faster["denominator"] == 80.0
    # Subtract before division so 100 -> 95 lands on the inclusive 5% boundary.
    rule = _frozen(plateau={"window": 1, "epsilon": 0.05})
    for metric, before, after in (("minimize", 100, 95), ("maximize", 95, 100)):
        record = _record(1, "reuse", outcome="adopted", before=before, score=after)
        assert policy_module.plateau(rule, [record], metric)["improvement"] == 0.05


def test_plateau_includes_the_decimal_boundary_without_widening_it():
    rule = _frozen(plateau={"window": 1, "epsilon": 0.01})
    for metric, before, after in (("maximize", 1.98, 2.0), ("minimize", 2.0, 1.98)):
        record = _record(1, "reuse", outcome="adopted", before=before, score=after)
        assert policy_module.plateau(rule, [record], metric)["improvement"] == 0.01
        target = math.inf if metric == "maximize" else 0
        record["best_after"]["score"] = math.nextafter(after, target)
        assert policy_module.plateau(rule, [record], metric) is None


@pytest.mark.parametrize("metric,before,score,expected", [
    # A 1.25x speedup is a 20% latency reduction; a 1.0528x speedup is 5.015%, not 5%.
    ("maximize", 1.0, 1.25, 0.2), ("maximize", 1.0, 1.0528, 1 - 1 / 1.0528),
    ("minimize", 100.0, 95.0, 0.05), ("minimize", 80.0, 80.0, 0.0),
    ("maximize", 1.0, 0.99, 0.0), ("maximize", None, 1.1, 0.0), ("maximize", 0, 1.1, 0.0),
])
def test_reward_is_the_relative_gain_of_an_adopted_candidate(metric, before, score, expected):
    assert policy_module.reward(metric, "adopted", before, score) == pytest.approx(expected)
    for outcome in ("not_better_than_best", "not_eligible", "baseline_identity"):
        assert policy_module.reward(metric, outcome, before, score) == 0.0


def test_settle_attributes_conclusive_rounds_and_skips_inconclusive_ones():
    policy = _frozen()
    direction = policy_module.initial(policy, _state(), policy_module.ACTIVE)
    direction["attempts"] = 3
    adopted = _record(1, "reuse", outcome="adopted", score=1.05)
    policy_module.settle(direction, adopted, "maximize")
    failed = _record(2, "fusion", status="candidate_failure", score=None)
    policy_module.settle(direction, failed, "maximize")
    assert adopted[policy_module.STATE_KEY]["reward"] == pytest.approx(1 - 1 / 1.05)
    assert failed[policy_module.STATE_KEY]["reward"] == 0.0
    assert failed[policy_module.STATE_KEY]["conclusive"] is True
    inconclusive = _record(3, "rope", status="infrastructure_failure", score=None)
    original = dict(inconclusive[policy_module.STATE_KEY])
    policy_module.settle(direction, inconclusive, "maximize")
    assert inconclusive[policy_module.STATE_KEY] == {
        **original, "conclusive": False, "reward": None}
    assert direction["arms"] == {"reuse": {"pulls": 1, "reward": pytest.approx(1 - 1 / 1.05)},
                                 "fusion": {"pulls": 1, "reward": 0.0},
                                 "rope": {"pulls": 0, "reward": 0.0}}


def test_sync_keeps_a_valid_receipt_and_reissues_for_a_new_diagnosis():
    policy = _frozen()
    state = _state()
    direction = policy_module.initial(policy, state, policy_module.ACTIVE)
    direction = policy_module.sync(direction, policy, _ties(state, 1))
    first = direction["receipt"]["id"]
    assert policy_module.sync(direction, policy, _ties(state, 1))["receipt"]["id"] == first
    assert len(direction["decisions"]) == 1
    direction["attempts"] = 1
    policy_module.attribute(direction, "reuse", 0.2)
    # A different bottleneck starts fresh statistics.
    state["diagnoses"].append({"id": "diagnosis-2", "bottleneck": "memory"})
    direction = policy_module.sync(direction, policy, _ties(state, 1, "diagnosis-2"))
    assert direction["epoch"] == 1
    # The reset records its evidence: the diagnosis that started the epoch.
    assert direction["resets"] == [{
        "epoch": 1, "round": 1, "attempts": 1, "reason": "diagnosis",
        "diagnosis_id": "diagnosis-2", "reference_epoch": None}]
    assert direction["arms"]["reuse"] == {"pulls": 0, "reward": 0.0}
    assert direction["receipt"]["id"] != first and direction["receipt"]["epoch"] == 1
    # An ordinary incumbent improvement keeps the statistics and renews only the round.
    state["best"]["sha256"] = "next"
    direction = policy_module.sync(direction, policy, _ties(state, 2, "diagnosis-2"))
    assert direction["epoch"] == 1 and direction["receipt"]["round"] == 2
    state["reference_epoch"] = 3
    direction = policy_module.sync(direction, policy, _ties(state, 2, "diagnosis-2"))
    assert direction["epoch"] == 2 and direction["resets"][-1]["reason"] == "reference_epoch"
    assert direction["resets"][-1]["reference_epoch"] == 3
    assert direction["resets"][-1]["diagnosis_id"] == "diagnosis-2"


def test_attempt_cap_exhausts_the_policy_without_a_receipt():
    policy = _frozen(attempt_cap=3)
    direction = policy_module.initial(policy, _state(), policy_module.ACTIVE)
    direction = policy_module.sync(direction, policy, _ties(_state(), 1))
    direction["attempts"] = 3
    direction = policy_module.sync(direction, policy, _ties(_state(), 3))
    assert direction["phase"] == policy_module.EXHAUSTED and direction["receipt"] is None
    assert len(direction["decisions"]) == 1
    assert policy_module.sync(direction, policy, _ties(_state(), 4)) is direction
    with pytest.raises(ValueError, match="at least one attempt per declared mechanism"):
        policy_module.validate(_document(attempt_cap=2))


def test_advance_issues_no_decision_once_the_search_cannot_continue():
    policy = _frozen()
    plan = {policy_module.POLICY_KEY: policy, "selection": {"direction": "maximize"},
            "round_limit": 8}
    state = _state()
    direction = policy_module.initial(policy, state, policy_module.ACTIVE)
    for stopped in ({"state": "completed"}, {"integrity_error": "changed"},
                    {"pending": {"path": "rounds/round-01"}}):
        policy_module.advance(direction, policy, {**state, **stopped}, plan, "diagnosis-1")
        assert direction["receipt"] is None and direction["decisions"] == []
    # A session held at a cleanup gate keeps its decision for the release.
    held = {**state, "state": "blocked", "cleanup_unconfirmed": {"attempt": "round-01"}}
    policy_module.advance(direction, policy, held, plan, "diagnosis-1")
    assert direction["receipt"]["round"] == 1


def _drive(policy, state, plan, outcomes):
    """Settle rounds the way Manager does: decide, admit, settle, then re-evaluate."""
    direction = policy_module.initial(policy, state, policy_module.ARMED)
    state[policy_module.STATE_KEY] = direction
    for number in range(1, policy["plateau"]["window"] + 1):
        record = _record(number, "reuse")
        del record[policy_module.STATE_KEY]
        state["rounds"].append(record)
    policy_module.advance(direction, policy, state, plan, "diagnosis-1")
    for status, outcome, score in outcomes:
        receipt = direction["receipt"]
        record = _record(receipt["round"], receipt["mechanism_id"], status, outcome,
                         state["best"]["score"], score, kind=receipt["kind"], receipt=receipt["id"])
        direction["attempts"] += 1
        direction["receipt"] = None
        state["rounds"].append(record)
        policy_module.settle(direction, record, plan["selection"]["direction"])
        if status == "completed":
            state["best"]["score"] = max(state["best"]["score"], score)
        policy_module.advance(direction, policy, state, plan, "diagnosis-1")
    return direction


def test_verify_recomputes_statistics_from_retained_records():
    policy = _frozen(attempt_cap=3)
    plan = {policy_module.POLICY_KEY: policy, "selection": {"direction": "maximize"},
            "round_limit": 8}
    state = _state()
    direction = _drive(policy, state, plan, [
        ("completed", "adopted", 1.05),
        ("candidate_failure", "not_eligible", None),
        ("infrastructure_failure", "not_better_than_best", None)])
    policy_module.verify(state, plan)
    assert direction["phase"] == policy_module.EXHAUSTED
    assert [record[policy_module.STATE_KEY]["kind"]
            for record in policy_module.attributed(state)] == ["initialization"] * 3
    # A repeated settlement, a dropped attempt or a lost decision is visible on the next load.
    original = json.loads(json.dumps(state))
    for mutate in (
        lambda copy, tied: policy_module.attribute(tied, "reuse", 0.05),
        lambda copy, tied: tied.update(attempts=2),
        lambda copy, tied: tied["decisions"].pop(),
        lambda copy, tied: tied["decisions"][0].update(round=29),
        lambda copy, tied: tied["stop"].update(reason="no_available_mechanism"),
        lambda copy, tied: copy["rounds"].reverse(),
        lambda copy, tied: (copy["rounds"][-3][policy_module.STATE_KEY].update(reward=0.7),
                            tied["arms"]["reuse"].update(reward=0.7)),
        lambda copy, tied: tied["arms"].update(unknown={"pulls": 0, "reward": 0.0}),
        lambda copy, tied: tied.update(config_sha256="0" * 64),
        lambda copy, tied: tied.update(arms=[]),
        lambda copy, tied: tied.update(decisions=[{"id": "direction-001", "kind": "mystery"}]),
        lambda copy, tied: copy["rounds"][-3][policy_module.STATE_KEY].update(receipt=5),
        lambda copy, tied: copy.pop(policy_module.STATE_KEY),
        # A round claims a mechanism its decision never selected, with statistics to match.
        lambda copy, tied: (
            copy["rounds"][-2][policy_module.STATE_KEY].update(mechanism_id="rope"),
            tied["arms"].update(fusion={"pulls": 0, "reward": 0.0},
                                rope={"pulls": 1, "reward": 0.0})),
        # A round claims an available set its decision never logged.
        lambda copy, tied: copy["rounds"][-3][policy_module.STATE_KEY].update(excluded=["rope"]),
        # The epoch counter and the reset records disagree.
        lambda copy, tied: tied.update(resets=[{"epoch": 1}]),
        lambda copy, tied: tied.update(epoch=1),
    ):
        copy = json.loads(json.dumps(original))
        with pytest.raises(ValueError, match="Direction"):
            mutate(copy, copy[policy_module.STATE_KEY])
            policy_module.verify(copy, plan)


def test_verify_counts_an_in_flight_and_an_unrun_attempt_without_a_reward():
    policy = _frozen(attempt_cap=3)
    plan = {policy_module.POLICY_KEY: policy, "selection": {"direction": "maximize"},
            "round_limit": 8}
    state = _state()
    direction = _drive(policy, state, plan, [("completed", "adopted", 1.05)])
    outstanding = direction["receipt"]
    admitted = outstanding["mechanism_id"]
    pending = {key: value for key, value
               in _record(outstanding["round"], admitted, kind=outstanding["kind"],
                          receipt=outstanding["id"]).items()
               if key not in ("assessment", "selection", "best_after")}
    pending["diagnosis_id"] = "diagnosis-1"
    # Admission consumes the receipt before execution; the attempt is journalled as pending.
    direction["attempts"] += 1
    direction["receipt"] = None
    state["pending"] = pending
    policy_module.verify(state, plan)
    with pytest.raises(ValueError, match="Direction pending"):
        policy_module.verify({**state, "pending": {**pending, "diagnosis_id": "old"}}, plan)
    # The in-flight attempt is already an exposure, with the kind of the decision that admitted it.
    assert policy_module.exposures(state) == {**NO_EXPOSURE, "initialization": 2}
    # A round stopped before runtime evaluation is retained as an unrun attempt.
    state["pending"] = None
    state["unrun_attempts"] = [
        {**pending, "assessment": {"status": "not_started", "score": None}}]
    policy_module.advance(direction, policy, state, plan, "diagnosis-1")
    policy_module.verify(state, plan)
    assert direction["attempts"] == 2 and admitted == "fusion"
    assert direction["arms"]["reuse"]["pulls"] == 1 and direction["arms"][admitted]["pulls"] == 0
    assert policy_module.exposures(state) == {**NO_EXPOSURE, "initialization": 2}
    assert len(policy_module.report(direction, policy, state)["sequence"]) == 1
    dropped = json.loads(json.dumps(state))
    dropped["unrun_attempts"] = []
    with pytest.raises(ValueError, match="Direction attempts differ"):
        policy_module.verify(dropped, plan)


def test_round_robin_counts_its_own_choices_when_ucb_favors_one_mechanism():
    policy = _frozen(alpha=0.01, attempt_cap=6)
    state = _state()
    plan = {policy_module.POLICY_KEY: policy, "selection": {"direction": "maximize"},
            "round_limit": 9}
    direction = _drive(policy, state, plan, [("completed", "adopted", 2.0)]
                       + [("completed", "not_better_than_best", 1.0)] * 5)
    policy_module.verify(state, plan)
    assert direction["stop"] == {"reason": "attempt_cap", "round": 10}
    report = policy_module.report(direction, policy, state)
    assert [row["mechanism_id"] for row in report["sequence"]] == IDS + ["reuse"] * 3
    assert [row["mechanism_id"] for row in report["round_robin_replay"]] == IDS * 2


def test_report_replays_round_robin_under_the_observed_available_sets():
    policy = _frozen()
    state = _state()
    plan = {policy_module.POLICY_KEY: policy, "selection": {"direction": "maximize"},
            "round_limit": 8}
    direction = _drive(policy, state, plan,
                       [("completed", "adopted", 1.05), ("completed", "not_better_than_best", 1.03),
                        ("completed", "not_better_than_best", 1.03),
                        ("completed", "not_better_than_best", 1.03)])
    report = policy_module.report(direction, policy, state)
    assert [row["mechanism_id"] for row in report["sequence"]] == [
        "reuse", "fusion", "rope", "reuse"]
    assert [row["kind"] for row in report["sequence"]] == [
        "initialization", "initialization", "initialization", "score_based"]
    assert [row["reward"] for row in report["sequence"]] == [
        pytest.approx(1 - 1 / 1.05), 0.0, 0.0, 0.0]
    assert [row["mechanism_id"] for row in report["round_robin_replay"]] == IDS + ["reuse"]
    # Only the score-based choice between tried mechanisms is an effective UCB exposure.
    assert report["effective_exposures"] == 1 and report["exposures"] == {
        **NO_EXPOSURE, "initialization": 3, "score_based": 1}
    view = policy_module.view(direction, policy, state, "maximize")
    assert view["effective_exposures"] == 1
    # The status names the comparison base of the window beside its gain.
    assert view["window"] == {"conclusive_rounds": 7, "window": 3, "improvement": 0.0,
                              "epsilon": 0.01, "incumbent_before_window": 1.05}
    assert view["plateau"]["round"] == 3
    assert view["phase"] == "active" and view["arms"][0] == {
        "id": "reuse", "skills": ["host-overhead-optimization"], "pulls": 2,
        "mean_reward": pytest.approx((1 - 1 / 1.05) / 2)}
    assert view["arms"][2]["mean_reward"] == 0.0 and view["receipt"]["round"] == 8


def test_decisions_log_the_availability_fallback_and_keep_absent_statistics():
    policy = _frozen()
    direction = policy_module.initial(policy, _state(), policy_module.ACTIVE)
    policy_module.attribute(direction, "reuse", 0.2)
    # Without an applicability filter the available set is every declared mechanism
    # minus the recorded exclusions; the decision logs both the set and the fallback.
    receipt = policy_module.decide(policy, direction, 4, None, ["fusion", "rope"])
    assert receipt["available"] == ["fusion", "rope"] and receipt["excluded"] == ["reuse"]
    assert receipt["availability"] == "declared_minus_exclusions"
    assert receipt["kind"] == "initialization" and receipt["mechanism_id"] == "fusion"
    # A mechanism outside the available set keeps its statistics within the epoch.
    assert direction["arms"]["reuse"] == {"pulls": 1, "reward": pytest.approx(0.2)}
    single = policy_module.decide(policy, direction, 5, None, ["rope"])
    assert single["kind"] == "singleton" and single["mechanism_id"] == "rope"
    assert single["excluded"] == ["reuse", "fusion"]
    whole = policy_module.decide(policy, direction, 6)
    assert whole["excluded"] == [] and whole["availability"] == "all_declared"
    assert whole["available"] == IDS


def test_the_index_ranks_available_mechanisms_with_every_pull_of_the_epoch():
    policy = _frozen(alpha=0.05)
    direction = policy_module.initial(policy, _state(), policy_module.ACTIVE)
    for mechanism, value in zip(IDS, (0.10, 0.02, 0.0)):
        policy_module.attribute(direction, mechanism, value)
    receipt = policy_module.decide(policy, direction, 4, None, ["fusion", "rope"])
    # N counts all three conclusive pulls of the epoch, including the absent mechanism.
    bonus = 0.05 * math.sqrt(2 * math.log(4))
    assert (receipt["kind"], receipt["mechanism_id"]) == ("score_based", "fusion")
    assert receipt["scores"] == pytest.approx({"fusion": 0.02 + bonus, "rope": bonus})


def test_exclusions_reselect_without_an_attempt_and_stop_when_nothing_remains():
    policy = _frozen()
    state = _state()
    direction = policy_module.sync(
        policy_module.initial(policy, state, policy_module.ACTIVE), policy, _ties(state, 4))
    first = direction["receipt"]["id"]
    policy_module.exclude(direction, "reuse", "  operator absent from this graph  ", 10.0)
    direction = policy_module.sync(direction, policy, _ties(state, 4))
    second = direction["receipt"]
    assert (second["id"], second["mechanism_id"]) != (first, "reuse")
    assert second["mechanism_id"] == "fusion"
    assert second["available"] == ["fusion", "rope"] and second["excluded"] == ["reuse"]
    assert direction["exclusions"] == [{
        "mechanism_id": "reuse", "receipt": first, "epoch": 0,
        "reason": "operator absent from this graph", "recorded_at": 10.0}]
    # The reselect spends the decision, not an attempt.
    assert direction["attempts"] == 0 and len(direction["decisions"]) == 2
    policy_module.exclude(direction, "fusion", "unsupported shape", 11.0)
    direction = policy_module.sync(direction, policy, _ties(state, 4))
    assert (direction["receipt"]["kind"], direction["receipt"]["mechanism_id"]) == (
        "singleton", "rope")
    policy_module.exclude(direction, "rope", "kernel unavailable", 12.0)
    direction = policy_module.sync(direction, policy, _ties(state, 4))
    # An empty set stops the search instead of inventing an arm; nothing is outstanding.
    assert direction["phase"] == policy_module.EXHAUSTED and direction["receipt"] is None
    assert direction["stop"] == {"reason": "no_available_mechanism", "round": 4}
    # Nothing was admitted, so no decision counts as an exposure.
    assert policy_module.exposures(state) == NO_EXPOSURE
    # An epoch reset restores every declared mechanism; the exclusion stays in the log.
    restarted = policy_module.initial(policy, _state(), policy_module.ACTIVE)
    restarted.update(attempts=2, exclusions=[{
        "mechanism_id": "reuse", "receipt": "direction-001", "epoch": 0, "reason": "x"}])
    state["diagnoses"].append({"id": "diagnosis-2", "bottleneck": "memory"})
    direction = policy_module.sync(restarted, policy, _ties(state, 4, "diagnosis-2"))
    assert direction["exclusions"][0]["epoch"] == 0 and direction["attempts"] == 2
    assert direction["receipt"]["available"] == IDS and direction["receipt"]["excluded"] == []


def test_verify_replays_exclusions_and_refuses_a_decision_consumed_twice():
    policy = _frozen()
    plan = {policy_module.POLICY_KEY: policy, "selection": {"direction": "maximize"},
            "round_limit": 8}
    state = _state()
    direction = _drive(policy, state, plan, [])
    policy_module.exclude(direction, "reuse", "operator absent from this graph", 1.0)
    direction = policy_module.sync(direction, policy, _ties(state, 4))
    record = _record(4, "fusion", kind="initialization", available=["fusion", "rope"],
                     receipt=direction["receipt"]["id"])
    direction["attempts"] += 1
    direction["receipt"] = None
    state["rounds"].append(record)
    policy_module.settle(direction, record, "maximize")
    policy_module.advance(direction, policy, state, plan, "diagnosis-1")
    policy_module.verify(state, plan)
    original = json.loads(json.dumps(state))
    for mutate in (
        # Exclusions disappeared while the decisions still show them.
        lambda copy, tied: tied["exclusions"].clear(),
        # A mechanism outside the declared set, or an empty evidence text.
        lambda copy, tied: tied["exclusions"][0].update(mechanism_id="unknown"),
        lambda copy, tied: tied["exclusions"][0].update(reason=" "),
        # The same decision cannot admit an attempt and an exclusion.
        lambda copy, tied: tied["exclusions"][0].update(receipt=tied["decisions"][1]["id"]),
        lambda copy, tied: tied.update(receipt=None),
        lambda copy, tied: tied["receipt"].update(id=tied["decisions"][1]["id"]),
        lambda copy, tied: tied["receipt"].update(mechanism_id="reuse"),
        lambda copy, tied: tied["receipt"].update(incumbent="stale"),
        lambda copy, tied: tied.update(bottleneck="stale"),
        lambda copy, tied: tied.update(reference_epoch=123),
        # A decision cannot hide or invent an exclusion.
        lambda copy, tied: tied["decisions"][1]["excluded"].append("rope"),
        lambda copy, tied: tied["decisions"][0]["excluded"].append("rope"),
        # A stop record belongs to an exhausted policy only.
        lambda copy, tied: tied.update(stop={"reason": "attempt_cap", "round": 1}),
    ):
        copy = json.loads(json.dumps(original))
        with pytest.raises(ValueError, match="Direction"):
            mutate(copy, copy[policy_module.STATE_KEY])
            policy_module.verify(copy, plan)


def test_selection_draws_never_touch_another_generator(monkeypatch):
    """RNG separation: a selection stream is private to its decision."""
    stream = random.Random(99)
    expected = [stream.random() for _ in range(6)]

    def forbidden(*args, **kwargs):
        raise AssertionError("a selection draw must not use the process-wide generator")

    monkeypatch.setattr(random, "seed", forbidden)
    monkeypatch.setattr(random, "random", forbidden)
    monkeypatch.setattr(random, "randrange", forbidden)
    before = random.getstate()
    generation, observed, draws = random.Random(99), [], []
    for number in range(1, 7):
        draws.append(policy_module.selection_stream(7, 0, number).randrange(3))
        observed.append(generation.random())
    # A generation stream advanced between selection draws equals the stream alone, and
    # the process-wide generator did not move.
    assert observed == expected and random.getstate() == before
    assert set(draws) == {0, 1, 2}
    # A recorded draw is reproduced from the seed, epoch and round on replay or resume.
    assert policy_module.selection_stream(7, 0, 3).randrange(3) == draws[2]
