"""Deterministic VATS index costs. Run with pytest -s to inspect each transition."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from sys import getprofile, hash_info, setprofile
from threading import Barrier
from unittest.mock import Mock

import pytest

from inferrsi.contracts.claim import Verdict
from inferrsi.harness.manager.search import search_tree as tree
from tests.fixtures.speculative_search import add, attempt, contract, observe, receipt, start

_MAX_LEVELS = (hash_info.width + 4) // 5
_TABLES = (
    "node_meta", "depths_by_id", "attempts_by_id", "execution_keys", "latest_attempts",
    "receipts_by_attempt_id", "ev_info", "complete_ids",
)


class _ProbeKey:
    def __init__(self, value):
        self.value = value
        self.probes = 0

    def __hash__(self):
        self.probes += 1
        return hash(self.value)

    def __eq__(self, other):
        return self.value == other


def _routing_hash(key):
    return hash(key.value if isinstance(key, _ProbeKey) else key)


class _Slots(list):
    visits = 0

    def __getitem__(self, key):
        _Slots.visits += 1
        return super().__getitem__(key)


def _track_copies(update, table, key, value):
    leaves, pages = [], []

    def record(frame, event, function):
        if event == "c_call" and function.__name__ == "copy":
            source = function.__self__
            if isinstance(source, dict):
                leaves.append(len(source))
            elif isinstance(source, list):
                pages.append(len(source))

    previous = getprofile()
    try:
        setprofile(record)
        result = update(table, key, value)
    finally:
        setprofile(previous)
    return result, leaves, pages


@pytest.fixture(autouse=True)
def _require_indexed_paths(monkeypatch):
    # These fixtures are cacheable. A linear fallback bypasses the table probes
    # and would look like a reduction in point reads.
    for name, helper in vars(tree).items():
        if name.endswith("_linear") and callable(helper):
            error = AssertionError(f"unexpected linear fallback: {name}")
            monkeypatch.setattr(tree, name, Mock(side_effect=error))

    monkeypatch.setattr(tree, "hash", _routing_hash, raising=False)
    init = tree._Branch.__init__

    def traced_init(branch, pages):
        init(branch, _Slots(pages))

    monkeypatch.setattr(tree._Branch, "__init__", traced_init)
    update = tree._with_item

    def measured(table, key, value, shift=0):
        if not isinstance(table, _Metered):
            return update(table, key, value, shift)
        result, leaves, pages = _track_copies(update, table.data, key, value)
        counts = table.counts
        counts["copies"] += sum(leaves)
        counts["slots"] += sum(pages)
        counts["writes"] += 1
        if table.name == "depths_by_id":
            counts["depth_writes"] += 1

        old, new = table.data, result
        levels = 0
        while isinstance(old, tree._Branch):
            assert len(old.pages) == len(new.pages) == 32
            changed = [(a, b) for a, b in zip(old.pages, new.pages) if a is not b]
            ((old, new),) = changed
            levels += 1
        assert old is not new and len(old) <= 8
        assert leaves == [len(old)], "leaf copy budget"
        assert pages == [32] * levels, "page copy budget"
        while isinstance(new, tree._Branch):
            counts["splits"] += 1
            children = [p for p in new.pages if isinstance(p, tree._Branch)]
            assert len(children) <= 1
            levels += 1
            new = children[0] if children else None
        assert levels <= _MAX_LEVELS
        return _Metered(result, counts, table.name)

    monkeypatch.setattr(tree, "_with_item", measured)
    depth_of = tree._depth_of

    def measured_depth(index, node):
        before = index.depths_by_id
        depth = depth_of(index, node)
        after = index.depths_by_id
        if isinstance(before, _Metered) and not isinstance(after, _Metered):
            assert not before.data
            assert sum(1 for _ in _items(after)) == depth + 1
            before.counts["depth_writes"] += depth + 1
            before.counts["cold_entries"] += depth + 1
            index.depths_by_id = _Metered(after, before.counts, before.name)
        return depth

    monkeypatch.setattr(tree, "_depth_of", measured_depth)


def _items(page):
    if isinstance(page, tree._Branch):
        for child in page.pages:
            yield from _items(child)
    else:
        yield from page.items()


class _Metered:
    def __init__(self, data, counts, name):
        self.data = data
        self.counts = counts
        self.name = name

    def __bool__(self):
        return bool(self.data)

    def _read(self, operation, key):
        before = _Slots.visits
        probe = _ProbeKey(key)
        result = operation(probe)
        locators = _Slots.visits - before
        assert int(isinstance(self.data, tree._Branch)) <= locators <= _MAX_LEVELS
        self.counts["reads"] += probe.probes
        self.counts["locators"] += locators
        assert probe.probes == 1, "expected one terminal dictionary probe"
        return result

    def __contains__(self, key):
        return self._read(self.data.__contains__, key)

    def __getitem__(self, key):
        return self._read(self.data.__getitem__, key)

    def get(self, key):
        return self._read(self.data.get, key)


def _instrument(index, counts):
    for name in _TABLES:
        setattr(index, name, _Metered(getattr(index, name), counts, name))


@pytest.mark.parametrize("method", ["get", "__contains__", "__getitem__"])
def test_single_locator_rejects_redundant_probe(monkeypatch, method):
    counts = Counter()
    table = _Metered(tree._partition({i: i + 10 for i in range(9)}), counts, "node_meta")
    assert getattr(table, method)(1) == (True if method == "__contains__" else 11)
    assert (counts["reads"], counts["locators"]) == (1, 1)
    counts.clear()

    def redundant(branch, key):
        leaf = branch._leaf(key)
        lookup = getattr(dict, method)
        lookup(leaf, key)
        return lookup(leaf, key)

    monkeypatch.setattr(tree._Branch, method, redundant)
    with pytest.raises(AssertionError, match="terminal"):
        getattr(table, method)(1)
    assert (counts["reads"], counts["locators"]) == (2, 1)


@pytest.mark.parametrize("extra", ["leaf", "page"])
def test_rejects_redundant_path_copy(monkeypatch, extra):
    counts = Counter()
    branch = tree._partition({32 * i: i for i in range(8)} | {1: 1})
    table = _Metered(branch, counts, "node_meta")
    update = tree._with_item
    assert update(table, 0, 42)[0] == 42
    assert (counts["copies"], counts["slots"]) == (8, 32)
    counts.clear()

    def redundant(page, key, value, shift=0):
        if shift and extra == "leaf":
            page = page.copy()
        if shift and extra == "page":
            branch.pages.copy()
        return update(page, key, value, shift)

    monkeypatch.setattr(tree, "_with_item", redundant)
    with pytest.raises(AssertionError, match="copy budget"):
        tree._with_item(table, 0, 42)
    assert (counts["copies"], counts["slots"]) == ((16, 32) if extra == "leaf" else (8, 64))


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


def _check_transition(counts, before, after, field, writes, expected_reads):
    old, new = getattr(before, field), getattr(after, field)
    assert len(new) == len(old) + 1 and new[:-1] == old
    # Do not silently lose the probes on a cache rebuild or a replacement container.
    index = tree._index(after)
    assert all(isinstance(getattr(index, name), _Metered) for name in _TABLES)
    print(field, "index_copies", counts["copies"], "slots", counts["slots"],
          "splits", counts["splits"], "tuple_prefix", len(old), "lookups", counts["reads"],
          "locators", counts["locators"])
    assert counts["writes"] == writes
    assert counts["copies"] <= 8 * writes
    assert counts["slots"] + 32 * counts["splits"] <= 32 * _MAX_LEVELS * writes
    assert counts["reads"] == expected_reads
    counts.clear()


def _read_back(counts, state, settled):
    # Eight point reads: candidate (1), depth (2), missing (2), evidence (2), latest (1).
    for _ in range(2):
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
        print("read_back", counts["reads"], "locators", counts["locators"])
        assert counts["reads"] == 8
        assert counts["copies"] == counts["writes"] == 0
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
    _check_transition(counts, state, added, "candidates", 2, 4)
    _read_back(counts, added, False)

    binding = attempt(added, "extra", "objective")
    counts.clear()  # Exclude the fixture lookup that built the attempt.
    pending = tree.register_attempt(added, binding, expected_revision=added.revision)
    _check_transition(counts, added, pending, "attempts", 3, 5)
    _read_back(counts, pending, False)

    result = receipt(binding, objective=2)
    done = tree.record_receipt(pending, result, expected_revision=pending.revision)
    _check_transition(counts, pending, done, "receipts", 3, 5)
    assert done == native
    _read_back(counts, done, True)
    assert asdict(state) == original
    assert tree.accept(state).candidate_id == "root"
    assert tree.missing_checks(pending, "extra") == ("objective",)


@pytest.mark.parametrize("position", [0, 64, 128])
def test_one_completion_preserves_order_without_rescanning_candidates(position):
    state = start(configuration=contract(
        checks=("objective",), max_candidates=132, max_attempts=132,
    ))
    for i in range(129):
        state = add(state, f"m{i}")
        if i != position and i % 4 != 3:
            state = observe(state, f"m{i}", "objective", objective=1)
    previous = tree.complete_candidates(state)
    done = observe(state, f"m{position}", "objective", objective=2)
    expected = tuple(node for node in state.candidates
                     if node.candidate_id == "root" or int(node.candidate_id[1:]) % 4 != 3)
    sibling = add(done, "later")
    for branch in (sibling, done):
        counts = Counter()
        _instrument(tree._index(branch), counts)
        assert tree.complete_candidates(branch) == expected
        assert counts["reads"] <= len(previous).bit_length()
        assert counts["writes"] == 0
        counts.clear()
        assert tree.complete_candidates(branch) == expected
        assert counts["reads"] == 0
    assert tree.complete_candidates(state) is previous
    first = observe(state, f"m{position}", "objective", objective=2)
    next_state = observe(first, "m3", "objective", objective=3)
    assert tree.complete_candidates(next_state) == tuple(
        node for node in state.candidates if node in expected or node.candidate_id == "m3"
    )
    assert tree.complete_candidates(first) == expected


@pytest.mark.parametrize("mode", ["complete", "pending", "retries"])
def test_invalidation_bulk_build_allocates_each_branch_once(mode, monkeypatch):
    state = replace(_history(128, mode), dependencies=(tree.Dependency("cache", 0),))
    expected = tree.complete_candidates(state)
    cold = tree.invalidate(state, "cache", expected_revision=state.revision)
    assert id(cold) not in tree._INDEX_CACHE

    init, partition = tree._Branch.__init__, tree._partition
    allocated = []
    counts = Counter()

    def track_init(branch, pages):
        allocated.append(branch)
        init(branch, pages)

    def track_partition(entries, shift=0):
        if shift == 0:
            counts["entries"] += len(entries)
        if len(entries) > 8 and shift < hash_info.width:
            counts["routed"] += len(entries)
        return partition(entries, shift)

    def branches(table):
        if isinstance(table, tree._Branch):
            yield table
            for child in table.pages:
                yield from branches(child)

    monkeypatch.setattr(tree, "_with_item", Mock(side_effect=AssertionError("incremental rebuild")))
    monkeypatch.setattr(tree._Branch, "__init__", track_init)
    monkeypatch.setattr(tree, "_partition", track_partition)
    index = tree._index(cold)
    live = [page for name in _TABLES for page in branches(getattr(index, name))]
    assert len(allocated) == len(live) == len(set(live)) > 0
    assert set(allocated) == set(live)
    assert all(len(page.pages) == 32 for page in live)
    assert 9 * len(live) <= counts["routed"] <= _MAX_LEVELS * counts["entries"]
    populated = sum(bool(child) for page in live for child in page.pages)
    promoted = sum(isinstance(child, tree._Branch) for page in live for child in page.pages)
    slots = 32 * len(live)
    assert promoted <= populated <= slots
    print("bulk", mode, "nodes", len(live), "slot_writes", slots + populated + promoted,
          "entries", counts["entries"], "routed", counts["routed"])
    assert tree.complete_candidates(cold) == expected


def test_replayed_duplicate_candidate_keeps_every_occurrence_in_order():
    state = _history(9, "complete")
    state = add(state, "extra")
    replay = replace(state, candidates=(*state.candidates, state.candidates[-1]))
    assert tree.complete_candidates(replay) == state.candidates[:-1]
    done = observe(replay, "extra", "objective", objective=2)
    assert tree.complete_candidates(done) == replay.candidates
    assert tree.complete_candidates(replay) == state.candidates[:-1]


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
        expected_reads = 3 * depth + 7 if i == 0 else 4
        assert counts["cold_entries"] == (depth + 1 if i == 0 else 0)
        _check_transition(counts, state, child, "candidates", 2, expected_reads)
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
        others = [tree._index(s) for s in branches if s is not state]
        before = [dict(_items(idx.depths_by_id.data)) for idx in others]
        counts.clear()
        assert tree._candidate_depth(state, leaf) == depth
        assert 0 < counts["depth_writes"] <= depth
        print("fork cold", counts["reads"], "locators", counts["locators"])
        assert counts["reads"] <= 2 * depth + 1
        assert [dict(_items(idx.depths_by_id.data)) for idx in others] == before
    for state, cid, expected in ((right, "fork", 2), (parent, leaf, depth),
                                 (left, "fork", 1), (right, leaf, depth), (left, leaf, depth)):
        counts.clear()
        assert tree._candidate_depth(state, cid) == expected
        print("fork warm", counts["reads"], "locators", counts["locators"])
        assert counts["reads"] <= 2 and counts["depth_writes"] == 0
    with pytest.raises(ValueError, match="Unknown candidate"):
        tree.candidate(parent, "fork")
    assert [(asdict(s), hash(s)) for s in branches] == snapshots


def test_cold_depth_isolation_across_attempt_and_receipt_forks():
    state, leaf = _chain(32)
    parent = tree.invalidate(state, "cache", expected_revision=state.revision)
    binding = attempt(parent, leaf, "objective")
    pending = tree.register_attempt(parent, binding, expected_revision=parent.revision)
    done = tree.record_receipt(
        pending, receipt(binding, objective=2), expected_revision=pending.revision,
    )
    sibling = observe(parent, leaf, "objective", objective=3)
    branches = (done, parent, sibling, pending)
    counts = Counter()
    for branch in branches:
        _instrument(tree._index(branch), counts)
    for i, branch in enumerate(branches):
        counts.clear()
        assert tree._candidate_depth(branch, leaf) == 32
        print("receipt fork", counts["reads"], "locators", counts["locators"])
        assert counts["reads"] <= 2 * 32 + 2
        for j, other in enumerate(branches):
            depths = tree._index(other).depths_by_id
            assert depths.get(leaf) == (32 if j <= i else None)
            assert depths.get("c1") == (1 if j <= i else None)
    assert tree.evidence(parent, leaf) == tree.evidence(pending, leaf) == {}
    assert tree.evidence(done, leaf)["objective"].objective == 2
    assert tree.evidence(sibling, leaf)["objective"].objective == 3


@pytest.mark.parametrize("collision", [False, True])
def test_shared_hash_prefix_and_full_collision_keep_distinct_keys(collision):
    class Key(str):
        def __hash__(self):
            return 0 if collision else int(self) << 10

        def __lt__(self, other):
            raise AssertionError("index keys need not be orderable")

    table = {}
    for i in range(20):
        table = tree._with_item(table, Key(str(i)), i)
    key = Key("7")
    left = tree._with_item(table, key, 71)
    right = tree._with_item(table, key, 72)
    for page, expected in ((left, 71), (right, 72), (table, 7)):
        assert page[key] == expected
        assert Key("20") not in page
        assert dict(_items(page)) == {Key(str(i)): expected if i == 7 else i for i in range(20)}
        for i in range(20):
            assert page.get(Key(str(i))) == (expected if i == 7 else i)


def test_concurrent_cold_reads_merge_both_paths():
    state, leaf = _chain(16)
    state = add(state, "other")
    state = tree.invalidate(state, "cache", expected_revision=state.revision)
    index = tree._index(state)
    both_cold = Barrier(2, timeout=10)

    class Cold(dict):
        def get(self, key):
            if key in (leaf, "other"):
                both_cold.wait()
            return super().get(key)

    index.depths_by_id = Cold()
    with ThreadPoolExecutor(max_workers=2) as pool:
        depths = pool.map(lambda cid: tree._candidate_depth(state, cid), (leaf, "other"))
        assert list(depths) == [16, 1]
    assert index.depths_by_id.get(leaf) == 16
    assert index.depths_by_id.get("other") == 1
