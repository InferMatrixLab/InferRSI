"""Synthetic CPU scheduling inputs for block boundaries and overlapping requests."""

import json
import random
from copy import deepcopy

import pytest
from stream_pool_cpu import pressure, task


@pytest.fixture
def spec():
    return json.loads((task.HERE / "cases/scenarios.json").read_bytes())


def test_variations_are_bounded_repeatable_and_private(spec):
    original = deepcopy(spec)
    state = random.getstate()
    cases = pressure.variations(spec)
    repeated = pressure.variations(spec)
    changed = pressure.variations(spec | {"seed": spec["seed"] + 1})
    assert random.getstate() == state
    assert original == spec and cases == repeated
    assert len(cases) == len({case["id"] for case in cases}) == 5
    for case, other in zip(cases, changed, strict=True):
        assert case["requests"] != other["requests"]
        assert case["max_steps"] == spec["max_steps"]
        assert 1 <= case["slots"] <= len(case["requests"]) <= 3
        assert case["capacity"] == spec["capacity"]
        for row in case["requests"].values():
            assert 0 < len(row["tokens"]) <= 3
            assert len(row["tokens"]) + len(row["prompt"]) <= 128
    cases[0]["requests"]["A"]["tokens"].clear()
    assert repeated == pressure.variations(spec)


def test_block_boundaries_and_cancellation_have_concurrent_peers(spec):
    cases = {case["id"]: case for case in pressure.variations(spec)}
    size = spec["block_size"]
    mixed = cases["boundary_mixed"]
    cancel = cases["cancel_peer"]
    for case in (mixed, cancel):
        assert case["slots"] == 3
        assert [len(row["prompt"]) for row in case["requests"].values()] == [
            size - 1, size, size + 1,
        ]
    assert mixed["budget"] == 2 * size - 1
    assert cancel["cancel"] == "B" and cancel["budget"] == 3 * size
    chunk = cases["long_chunk"]
    assert chunk["budget"] < size and len(chunk["requests"]["A"]["prompt"]) > 3 * size


@pytest.mark.parametrize("name,slots,offset", [
    ("shared_readers", 3, 0),
    ("prefix_divergence", 1, -1),
])
def test_shared_prefix_ends_on_opposite_sides_of_cache_eligibility(spec, name, slots, offset):
    case = next(c for c in pressure.variations(spec) if c["id"] == name)
    prompts = [row["prompt"] for row in case["requests"].values()]
    end = 2 * spec["block_size"] + offset
    assert case["slots"] == slots
    assert all(prompt[:end] == prompts[0][:end] for prompt in prompts)
    assert len({prompt[end] for prompt in prompts}) == len(prompts)
