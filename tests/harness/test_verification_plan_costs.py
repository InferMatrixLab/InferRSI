"""CPU operation budgets for completion menus. Run with pytest -s to see the counts."""

from collections import Counter
from itertools import combinations

import pytest

from inferrsi.harness.manager.search import verification_plans as menus
from tests.fixtures.speculative_search import add, contract, start


def _workload(n, shape):
    state = start(configuration=contract(
        checks=("objective",), max_candidates=n + 1, max_attempts=n + 2,
    ))
    jobs = [menus.Job("prep", 1)] if shape == "shared" else []
    for i in range(n):
        cid = f"c{i:03}"
        state = add(state, cid)
        requires = ("prep",) if shape == "shared" else ()
        if (shape == "cross" and i == 1) or (shape == "chain" and i in (1, 2)):
            requires = (f"c{i - 1:03}",)
        conflicts = ("c000",) if shape == "chain" and i == 3 else ()
        jobs.append(menus.Job(cid, 1, cid, "objective", requires, conflicts))
    return state, jobs


def _expected(state, jobs, limit):
    # The fixture has one unit-cost job per check, in dependency order. Use sets,
    # not the implementation's bit masks. A prerequisite may complete another seed.
    by_id = {job.job_id: job for job in jobs}
    level, needed = {}, {}
    for job in jobs:
        level[job.job_id] = 1 + max((level[p] for p in job.prerequisites), default=0)
        needed[job.job_id] = {job.job_id}.union(*(needed[p] for p in job.prerequisites))
    seeds = [needed[j.job_id] for j in jobs if j.candidate_id is not None]
    plans = {}
    for size in range(1, limit + 1):
        for group in combinations(seeds, size):
            union = set.union(*group)
            if any(union.intersection(by_id[j].conflicts) for j in union):
                continue
            order = tuple(sorted(union, key=lambda j: (level[j], j)))
            completed = tuple(sorted(by_id[j].candidate_id for j in union if by_id[j].candidate_id))
            plans[order] = menus.Plan(
                completed, order, len(order), state.contract.search_id, state.revision,
            )
    return tuple(sorted(plans.values(), key=lambda p: (p.cost, p.job_ids)))


def _count_subsets(monkeypatch):
    """Tag job bits at enumeration, then count (seed & union) == seed, including misses."""
    counts = Counter()

    class Mask(int):
        def __or__(self, other):
            return Mask(int(self) | int(other))

        __ror__ = __or__

        def __and__(self, other):
            return Intersection(int(self) & int(other))

        __rand__ = __and__

    # A subclass gets comparison priority even on the right of a Mask.
    class Intersection(Mask):
        def __eq__(self, other):
            counts["tests"] += 1
            return int.__eq__(self, other)

    class Position(int):
        def __rlshift__(self, bit):
            counts["bits"] += 1
            return Mask(bit << int(self))

    def positions(items):
        for i, item in enumerate(items):
            yield (Position(i) if isinstance(item, menus.Job) else i), item

    monkeypatch.setattr(menus, "enumerate", positions, raising=False)
    return counts


def test_subset_probe_counts_both_equality_orders(monkeypatch):
    counts = _count_subsets(monkeypatch)
    jobs = [menus.Job("a", 1), menus.Job("b", 1)]
    seed, other = (1 << i for i, _ in menus.enumerate(jobs))
    for union, matches in ((seed | other, True), (other, False)):
        counts["tests"] = 0
        assert ((seed & union) == seed) is matches
        assert counts["tests"] == 1
        assert (seed == (seed & union)) is matches
        assert counts["tests"] == 2


@pytest.mark.parametrize("n,shape", [
    *((n, shape) for n in (32, 64, 128) for shape in ("independent", "shared", "cross")),
    (6, "chain"),
])
def test_completion_work_by_phase(n, shape, monkeypatch):
    state, jobs = _workload(n, shape)
    bounds = dict(available_budget=n + 2, available_jobs=n + 2, max_jobs=n + 2)
    # Increasing only the seed bound isolates singletons, pairs and DFS respectively.
    last_checks = last_unions = last_output = 0
    for limit in range(1, 4 if shape == "chain" else 3):
        options = dict(bounds, max_targets=limit)
        expected = _expected(state, jobs, limit)
        assert menus.completion_menu(state, jobs, **options) == expected
        with monkeypatch.context() as patch:
            counts = _count_subsets(patch)
            plans, singles = menus._completion_menu_with_singletons(state, jobs, **options)
        assert counts["bits"] == len(jobs)
        assert plans == expected
        if limit == 1:
            assert singles is plans
            expected_singles = expected
        else:
            assert singles == expected_singles
        identities = {id(plan) for plan in plans}
        assert all(id(plan) in identities for plan in singles)
        output = sum(len(plan.candidate_ids) for plan in plans)
        visits = counts["tests"] - last_checks
        unions = len(plans) - last_unions
        print(shape, n, "targets", limit, "subset_tests", visits,
              "unique_unions", unions, "completed", output - last_output)
        # Every check in these fixtures completes its own candidate. Even a
        # dependency may cost at most one subset test per emitted check.
        ceiling = 0 if shape in ("independent", "shared") else output - last_output
        assert 0 <= visits <= ceiling
        last_checks, last_unions, last_output = counts["tests"], len(plans), output


def test_pair_can_complete_a_third_candidate_in_two_halves(monkeypatch):
    state = start()
    jobs = []
    needs = {
        ("a", "quality"): ("z-quality",),
        ("b", "objective"): ("z-objective",),
    }
    for cid in ("z", "b", "a"):
        state = add(state, cid)
        for check in ("objective", "quality"):
            jobs.append(menus.Job(f"{cid}-{check}", 1, cid, check, needs.get((cid, check), ())))

    counts = _count_subsets(monkeypatch)
    plans, singles = menus._completion_menu_with_singletons(
        state, jobs, max_targets=2, max_jobs=6, available_jobs=6, available_budget=6,
    )
    assert [p.candidate_ids for p in plans] == [
        ("z",), ("a",), ("b",), ("a", "z"), ("b", "z"), ("a", "b", "z"),
    ]
    assert singles == plans[:3]
    assert counts["tests"] <= sum(len(p.job_ids) for p in plans)
