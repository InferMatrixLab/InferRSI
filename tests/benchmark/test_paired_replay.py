"""Offline acceptance examples for visible answers and missing observations."""

from itertools import product

import pytest

from inferrsi.benchmark.paired_agent.replay import Event, Trial, compare, replay

GOOD = Event(5, True, False)
BAD = Event(5, False, True)


@pytest.mark.parametrize("events,done,harm,first,wait", [
    ((), 0, 0, None, 60),
    ((GOOD,), 1, 0, 5, 5),
    ((BAD, Event(55, True, False)), 1, 1, 55, 55),
    ((BAD, Event(61, True, False)), 0, 1, None, 60),
    ((GOOD, Event(20, False, True)), 0, 1, 5, 60),
    ((GOOD, Event(20, False, True), Event(50, True, False)), 1, 1, 5, 50),
    ((GOOD, Event(60, True, False)), 1, 0, 5, 5),
    ((Event(60, True, False),), 1, 0, 60, 60),
])
def test_two_endpoints_and_sustained_time(events, done, harm, first, wait):
    result = replay(Trial(events), 60)
    assert result.completion == (done, done)
    assert result.exposure == (harm, harm)
    assert result.first == (first, first)
    assert result.wait == (wait, wait)
    assert result.attained(60) == (done, done)
    assert result.late_recovery == (bool(events) and events[-1].at > 60)


@pytest.mark.parametrize("exposed,bounds", [(True, (1, 1)), (None, (0, 1))])
def test_late_delivery_counts_toward_exposure_only(exposed, bounds):
    result = replay(Trial((GOOD, Event(70, False, exposed))), 60)
    assert result.exposure == bounds
    assert result.completion == (1, 1)
    assert result.first == result.wait == (5, 5)
    assert result.late_recovery is False


def test_missing_window_is_not_a_certificate_of_continued_correctness():
    trial = Trial((GOOD, Event(40, True, False)), gaps=((10, 20),))
    result = replay(trial, 60)
    assert result.completion == (1, 1) and result.exposure == (0, 1)
    assert result.first == (5, 5) and result.wait == (5, 40)
    assert result.attained(4) == (0, 0)
    assert result.attained(5) == (0, 1)
    assert result.attained(40) == (1, 1)
    assert compare(("pair",), {("pair", "A"): trial, ("pair", "B"): trial}, 60)[
        "wait_delta"
    ] == (-35, 35)
    no_start = replay(Trial((Event(40, True, False),), gaps=((0, 20),)), 60)
    assert no_start.first == no_start.wait == (0, 40)
    assert replay(Trial((BAD,), gaps=((10, 20),)), 60).exposure == (1, 1)


def test_all_assignments_remain_including_install_failures_and_absent_logs():
    trials = {("x", "A"): Trial((GOOD,)), ("x", "B"): Trial(()),
              ("y", "A"): Trial((BAD,), contaminated=True)}
    result = compare(("x", "y"), trials, 60)
    assert result["pairs"] == 2 and result["missing"] == [("y", "B")]
    assert result["contaminated"] == [("y", "A")]
    assert result["completion_delta"] == (-0.5, 0)
    assert result["exposure_delta"] == (-0.5, 0)
    assert result["wait_delta"] == (-2.5, 27.5)
    assert result["arms"]["B"]["completion"] == (0, 1)
    assert result["arms"]["B"]["exposure"] == (0, 1)
    assert result["arms"]["B"]["wait"] == (60, 120)
    assert not result["comparable"]
    with pytest.raises(ValueError):
        compare(("x",), trials, 60)
    with pytest.raises(ValueError):
        compare(("x", "x"), {}, 60)


def test_unknown_verdict_and_unreliable_clock():
    assert replay(Trial((BAD, Event(61, None, None))), 60).late_recovery is None
    assert not compare(("missing",), {}, 60)["comparable"]
    result = replay(Trial((GOOD, Event(30, None, None))), 60)
    assert result.completion == result.exposure == (0, 1)
    assert result.first == (5, 5) and result.wait == (5, 60)
    result = replay(Trial((GOOD,), clock_reliable=False), 60)
    assert result.first == (0, None) and result.wait == (0, 60)
    assert result.exposure == (0, 0) and result.completion == (0, 1)


@pytest.mark.parametrize("trial", [
    Trial((GOOD, Event(2, True, False))), Trial((Event(float("nan"), True, False),)),
    Trial((GOOD,), gaps=((3, 7),)), Trial((), gaps=((1, 4), (3, 5))),
    Trial((), gaps=((6, 2),)), Trial((Event(-1, False, False),)),
    Trial((Event(True, True, False),)), Trial((Event(0, "yes", False),)),
])
def test_bad_observation_is_not_scored(trial):
    with pytest.raises(ValueError):
        replay(trial, 60)


def test_bounds_cover_every_completion_of_a_missing_window():
    # Include changing one's mind twice inside a gap. Enumerate both boundary times.
    choices = (None, False, True)
    for before, after in product(choices, repeat=2):
        def event(at, value):
            return () if value is None else (Event(at, value, not value),)

        left, right = event(1, before), event(4, after)
        bound = replay(Trial(left + right, gaps=((2, 3),)), 5)
        worlds = [replay(Trial(left + event(2, a) + event(3, b) + right), 5)
                  for a, b in product(choices, repeat=2)]
        for field in ("completion", "exposure", "wait"):
            points = [getattr(world, field)[0] for world in worlds]
            assert getattr(bound, field) == (min(points), max(points))
        for t in range(6):
            curves = [world.attained(t)[0] for world in worlds]
            assert bound.attained(t) == (min(curves), max(curves))
