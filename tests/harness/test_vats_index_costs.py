"""Deterministic VATS index costs. Run with pytest -s to inspect each transition."""

from collections import Counter
from dataclasses import asdict
from unittest.mock import Mock

import pytest

from inferrsi.contracts.claim import Verdict
from inferrsi.harness.manager.search import search_tree as tree
from tests.fixtures.speculative_search import add, attempt, contract, observe, receipt, start

_TABLES = (
    "node_meta", "depths_by_id", "attempts_by_id", "execution_keys", "latest_attempts",
    "receipts_by_attempt_id", "ev_info", "complete_ids",
)


@pytest.fixture(autouse=True)
def _require_indexed_paths(monkeypatch):
    # These fixtures are cacheable. A linear fallback bypasses the table probes
    # and would look like a reduction in point reads.
    for name, helper in vars(tree).items():
        if name.endswith("_linear") and callable(helper):
            error = AssertionError(f"unexpected linear fallback: {name}")
            monkeypatch.setattr(tree, name, Mock(side_effect=error))


class _Metered:
    """Count entries copied and point reads on the actual dict/set operations."""

    def __init__(self, data, counts, name):
        self.data = data
        self.counts = counts
        self.name = name

    def copy(self):
        self.counts["copies"] += len(self.data)
        return _Metered(self.data.copy(), self.counts, self.name)

    def __contains__(self, key):
        self.counts["reads"] += 1
        return key in self.data

    def __getitem__(self, key):
        self.counts["reads"] += 1
        return self.data[key]

    def get(self, key):
        self.counts["reads"] += 1
        return self.data.get(key)

    def __setitem__(self, key, value):
        if self.name == "depths_by_id":
            self.counts["depth_writes"] += 1
        self.data[key] = value

    def add(self, key):
        self.data.add(key)


def _instrument(index, counts):
    for name in _TABLES:
        setattr(index, name, _Metered(getattr(index, name), counts, name))


def _history(n, mode):
    state = start(configuration=contract(
        checks=("objective",), max_candidates=n + 2, max_attempts=n + 2,
    ))
    if mode == "retries":
        # Grow attempt/receipt history without growing the candidate or evidence sets.
        state = add(state, "retry")
        for _ in range(n):
            state = observe(state, "retry", "objective", Verdict.INCONCLUSIVE)
    else:
        for i in range(n):
            cid = f"c{i}"
            state = add(state, cid)
            if mode == "pending":
                binding = attempt(state, cid, "objective")
                state = tree.register_attempt(state, binding, expected_revision=state.revision)
            else:
                state = observe(state, cid, "objective", objective=1)
    return state


def _check_transition(counts, before, after, field, ceiling, read_limit):
    old, new = getattr(before, field), getattr(after, field)
    assert len(new) == len(old) + 1 and new[:-1] == old
    # Do not silently lose the probes on a cache rebuild or a replacement container.
    index = tree._index(after)
    assert all(isinstance(getattr(index, name), _Metered) for name in _TABLES)
    print(field, "index_copies", counts["copies"], "tuple_prefix", len(old),
          "lookups", counts["reads"])
    assert counts["copies"] <= ceiling
    assert 0 < counts["reads"] <= read_limit
    counts.clear()


def _read_back(counts, state, settled):
    # Eight point reads: candidate (1), depth (2), missing (2), evidence (2), latest (1).
    # Only the first complete-list read after a passing receipt scans candidates.
    for extra in (len(state.candidates) if settled else 0, 0):
        counts.clear()
        assert tree.candidate(state, "extra") == state.candidates[-1]
        assert tree._candidate_depth(state, "extra") == 1
        assert tree.missing_checks(state, "extra") == (() if settled else ("objective",))
        assert tree.evidence(state, "extra") == (
            {"objective": state.receipts[-1]} if settled else {}
        )
        last = state.attempts[-1]
        expected = last if last.candidate_id == "extra" else None
        assert tree.latest_attempt(state, "extra", "objective") == expected
        assert tree.accept(state).candidate_id == ("extra" if settled else "root")
        assert ("extra" in {c.candidate_id for c in tree.complete_candidates(state)}) == settled
        print("read_back", counts["reads"])
        assert 0 < counts["reads"] <= 8 + extra
        assert counts["copies"] == counts["depth_writes"] == 0
    counts.clear()


@pytest.mark.parametrize("mode", ["complete", "pending", "retries"])
@pytest.mark.parametrize("n", [8, 32, 128])
def test_index_extension_and_read_back(n, mode, monkeypatch):
    state = _history(n, mode)
    original = asdict(state)
    native = observe(add(state, "extra"), "extra", "objective", objective=2)
    tree.complete_candidates(state)
    counts = Counter()
    _instrument(tree._index(state), counts)
    monkeypatch.setattr(tree, "_build_index", lambda _: pytest.fail("unexpected index rebuild"))
    nodes, attempts, receipts = len(state.candidates), len(state.attempts), len(state.receipts)
    print(mode, "N/A/R", nodes, attempts, receipts)
    added = add(state, "extra", dependencies=())
    _check_transition(counts, state, added, "candidates", 2 * nodes, 4)
    _read_back(counts, added, False)

    binding = attempt(added, "extra", "objective")
    counts.clear()  # Exclude the fixture lookup that built the attempt.
    pending = tree.register_attempt(added, binding, expected_revision=added.revision)
    _check_transition(counts, added, pending, "attempts", 2 * attempts + nodes, 5)
    _read_back(counts, pending, False)

    result = receipt(binding, objective=2)
    done = tree.record_receipt(pending, result, expected_revision=pending.revision)
    complete = nodes if mode == "complete" else 1
    _check_transition(counts, pending, done, "receipts", receipts + 2 * complete, 5)
    assert done == native
    _read_back(counts, done, True)
    assert asdict(state) == original
    assert tree.accept(state).candidate_id == "root"
    assert tree.missing_checks(pending, "extra") == ("objective",)


def _chain(depth):
    state = start(
        configuration=contract(
            checks=("objective",), max_candidates=depth + 3, max_depth=depth + 2,
        ),
        dependencies=(tree.Dependency("cache", 0),),
    )
    parent = "root"
    for i in range(1, depth + 1):
        state = add(state, f"c{i}", parent)
        parent = f"c{i}"
    return state, parent


@pytest.mark.parametrize("depth", [8, 32, 128])
def test_cold_depth_after_invalidation_then_warm_extension(depth, monkeypatch):
    state, leaf = _chain(depth)
    counts = Counter()
    build = tree._build_index

    def measured_build(current):
        index = build(current)
        _instrument(index, counts)
        counts["rebuilds"] += 1
        return index

    monkeypatch.setattr(tree, "_build_index", measured_build)
    state = tree.invalidate(state, "cache", expected_revision=state.revision)
    assert counts["rebuilds"] == 0
    for i in (0, 1):
        # Force the cold walk on the first transition itself, not in fixture setup.
        child = add(state, f"new{i}", leaf, dependencies=())
        print("depth", depth, "step", i, "builds", counts["rebuilds"],
              "depth_writes", counts["depth_writes"])
        assert counts["rebuilds"] == (1 if i == 0 else 0)
        # One write for the new candidate, plus at most the chain through root.
        assert counts["depth_writes"] <= (depth + 2 if i == 0 else 1)
        # Cold: scan for completed nodes, walk parents, probe cached depths.
        read_limit = 3 * depth + 7 if i == 0 else 4
        _check_transition(counts, state, child, "candidates", 2 * len(state.candidates), read_limit)
        assert tree._candidate_depth(child, f"new{i}") == depth + 1
        counts.clear()
        state = child


def test_lazy_depth_reads_are_local_to_each_branch(monkeypatch):
    depth = 32
    state, leaf = _chain(depth)
    parent = tree.invalidate(state, "cache", expected_revision=state.revision)
    # The same ID has different parents on the two forks.
    left = add(parent, "fork")
    right = add(parent, "fork", "c1")
    branches = (left, parent, right)
    snapshots = [(asdict(s), hash(s)) for s in branches]
    counts = Counter()
    for state in branches:
        _instrument(tree._index(state), counts)
    monkeypatch.setattr(tree, "_build_index", lambda _: pytest.fail("unexpected index rebuild"))
    for state in branches:
        others = [tree._index(s).depths_by_id.data for s in branches if s is not state]
        before = [table.copy() for table in others]
        counts.clear()
        assert tree._candidate_depth(state, leaf) == depth
        assert 0 < counts["depth_writes"] <= depth
        assert counts["reads"] <= 2 * depth + 1
        assert others == before
    for state, cid, expected in ((right, "fork", 2), (parent, leaf, depth),
                                 (left, "fork", 1), (right, leaf, depth), (left, leaf, depth)):
        counts.clear()
        assert tree._candidate_depth(state, cid) == expected
        assert counts["reads"] <= 2 and counts["depth_writes"] == 0
    with pytest.raises(ValueError, match="Unknown candidate"):
        tree.candidate(parent, "fork")
    assert [(asdict(s), hash(s)) for s in branches] == snapshots
