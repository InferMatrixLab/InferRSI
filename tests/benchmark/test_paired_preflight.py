"""All records are synthetic. A Probe is a fixture, never a client certification."""

import os
import pickle
import subprocess
import sys
from dataclasses import replace

import pytest

from inferrsi.benchmark.paired_agent.audit import Observation, audit
from inferrsi.benchmark.paired_agent.cards import Card, Rule, Sealed, Source, Span, digest
from inferrsi.benchmark.paired_agent.preflight import (
    Arm,
    Assignment,
    Conditions,
    Installation,
    Pair,
    Probe,
    freeze,
)
from inferrsi.benchmark.paired_agent.replay import Event, Trial


def sealed(data):
    return Sealed(data, digest(data))


def source(key, parents=()):
    return Source(key, "r1", sealed(key.encode()), parents)


COND = Conditions("client", "model-build", "low", "trace", "offline", "native-reader",
                  "cpu", "cold", 60, 1000, 0, 1)
PLUGIN = Installation(sealed(b"Find, Read"), "plugin", "runtime", digest(b"bundle"),
                      "generation", "revision", digest(b"index"), (source("other"),))
DENIED = frozenset({"host-checkout", "other-installs", "other-trials", "grader"})
GRADER = digest(b"grader")
HERE, THERE = Span(0, 0, 1), Span(1, 0, 1)


def pair(key):
    task = sealed(f"Locate interval {key}".encode())
    raw = (source(key), source("copy" + key))
    card = Card(key, task, raw, (Rule("interval", "fact", (HERE, THERE)),),
                True, GRADER, GRADER, True)
    mounts = tuple((s.revision, s.content.pin) for s in raw)
    a = Probe(task.data, COND, mounts, (), False, DENIED, True, True)
    b = replace(a, copies=(PLUGIN,), discoverable=True)
    return Pair(key, card, Arm(key+"a", key+"ah", key+"ac", (HERE,), a),
                Arm(key+"b", key+"bh", key+"bc", (THERE,), b), (), True)


P, Q = pair("x"), pair("y")


def register(p=P, q=Q, plugin=PLUGIN):
    return freeze((p, q), COND, plugin, size=2, seed=17)


def test_balanced_frozen_ledger_zero_calls_and_failed_install_are_retained():
    ledger = register()
    assert ledger == register() and {a.first for a in ledger} == {"A", "B"}
    zero_calls = Trial((Event(5, True, False),))
    failed = replace(Q.b.probe, discoverable=False, copies=())
    observed = {
        ("x", "A"): Observation(Trial(()), P.a.probe, P.a.probe),
        ("x", "B"): Observation(zero_calls, P.b.probe, P.b.probe),
        ("y", "B"): Observation(Trial(()), failed, failed),
    }
    report = audit(ledger, observed)
    assert report["arms"]["B"]["completion"] == (1, 1)
    assert report["outcomes"]["y", "B"].exposure == (0, 0)
    assert report["missing"] == [("y", "A")]
    assert report["failed_audits"] == [("y", "B")]
    assert not report["comparable"] and report["pairs"] == 2
    with pytest.raises(ValueError):
        audit(ledger, {("replacement", "A"): observed["x", "B"]})


@pytest.mark.parametrize("change", [
    {"instructions": P.card.task.data + b" "}, {"voluntary": False}, {"clean_start": False},
    {"conditions": replace(COND, network="online")}, {"conditions": replace(COND, retries=2)},
    {"conditions": replace(COND, tokens=1200)}, {"mounts": ()}, {"denied": DENIED - {"grader"}},
    {"copies": (PLUGIN, PLUGIN)}, {"discoverable": False}, {"copies": ()},
])
def test_identical_task_permissions_budget_and_client_probe(change):
    with pytest.raises(ValueError):
        register(replace(P, b=replace(P.b, probe=replace(P.b.probe, **change))))


@pytest.mark.parametrize("candidate", [
    replace(P, a=replace(P.a, probe=P.b.probe)),
    replace(P, a=replace(P.a, route=())), replace(P, b=replace(P.b, route=(Span(1, 1, 2),))),
    replace(P, b=replace(P.b, history=Q.a.cache)),
    replace(P, ancestry=None), replace(P, semantic_overlap_excluded=False),
    replace(P, card=replace(P.card, blind_candidate=False)),
    replace(P, card=replace(P.card, prepared_with=digest(b"new grader"))),
    replace(P, card=replace(P.card, task=Sealed(b"different", P.card.task.pin))),
    Q, replace(P, card=Q.card),
])
def test_ineligible_material_and_reused_state_cannot_enter_assignment(candidate):
    with pytest.raises(ValueError):
        register(candidate)


@pytest.mark.parametrize("origin", [
    source("other", None),
    source("x"), source("elsewhere", (source("copyx"),)),
    replace(source("same content"), content=P.card.raw[0].content),
    replace(source("same prompt"), content=P.card.task),
    replace(source("rewritten"), identity="x", revision="v2"),
    source("generated", (source("review"),)),
])
def test_ancestors_on_both_sides_include_generated_data_and_review_snapshots(origin):
    p = replace(P, ancestry=(source("summary", (source("review"),)),))
    with pytest.raises(ValueError, match="lineage|shared"):
        register(p, plugin=replace(PLUGIN, knowledge=(origin,)))


@pytest.mark.parametrize("drift", [
    {"view_sha256": digest(b"updated index")}, {"generation": "other"},
    {"revision": "new"}, {"discovery": sealed(b"different description")},
    {"runtime_version": "v2"}, {"content_sha256": digest(b"another build")},
])
def test_preflight_and_both_post_assignment_checks_use_actual_installation(drift):
    changed = replace(P.b.probe, copies=(replace(PLUGIN, **drift),))
    with pytest.raises(ValueError):
        register(replace(P, b=replace(P.b, probe=changed)))
    for probes in [(P.b.probe, changed), (changed, P.b.probe), (None, P.b.probe)]:
        report = audit(register(), {("x", "B"): Observation(Trial(()), *probes)})
        assert report["contaminated"] == [("x", "B")]
        assert len(report["outcomes"]) == 4


def test_unchecked_or_corrupt_seal_and_unbalanced_count_rejected():
    with pytest.raises(ValueError, match="digest"):
        register(plugin=replace(PLUGIN, discovery=Sealed(b"extra hint", PLUGIN.discovery.pin)))
    with pytest.raises(ValueError, match="even number"):
        freeze((P,), COND, PLUGIN, size=1, seed=0)
    with pytest.raises(ValueError, match="even number"):
        freeze((P, Q), COND, PLUGIN, size=4, seed=0)


def batch(keys, *, conditions=COND, seed=17):
    """Freeze distinct cards and isolation roots with both arms in one stratum."""
    pairs = []
    for key in keys:
        row = pair(key)
        a = replace(row.a, probe=replace(row.a.probe, conditions=conditions))
        b = replace(row.b, probe=replace(row.b.probe, conditions=conditions))
        pairs.append(replace(row, a=a, b=b))
    return freeze(tuple(pairs), conditions, PLUGIN, size=len(pairs), seed=seed)


def observations(ledger, trials=None):
    """Complete endpoint checks, including on rows changed before the join."""
    trials = {} if trials is None else trials
    result = {}
    for row in ledger:
        for name, arm in (("A", row.pair.a), ("B", row.pair.b)):
            key = row.pair.key, name
            result[key] = Observation(trials.get(key, Trial(())), arm.probe, arm.probe)
    return result


def test_mixed_deadlines_cannot_move_late_answers_inside_the_window():
    short = batch("ab")
    long = batch("cd", conditions=replace(COND, seconds=120))
    answer = Trial((Event(90, True, False),))
    logs = observations(short + long, {("c", "B"): answer, ("d", "B"): answer})

    # With the original 120 s registration, both B answers are on time.
    valid = audit(long, {key: obs for key, obs in logs.items() if key[0] in "cd"})
    assert valid["comparable"]
    assert valid["completion_delta"] == (1, 1)
    for rows in (short + long, long + short):
        with pytest.raises(ValueError):
            audit(rows, logs)


def test_even_balanced_subset_and_interior_omissions_lose_the_registered_denominator():
    ledger = batch("abcdef")
    balanced = tuple(next(r for r in ledger if r.first == first) for first in "AB")
    for rows in (ledger[:1], balanced, ledger[:2] + ledger[3:], ledger[1:-1]):
        # Dropping the corresponding observations exposes no unassigned keys.
        with pytest.raises(ValueError):
            audit(rows, observations(rows))


def test_same_size_and_conditions_do_not_prove_batch_membership():
    left, right = batch("abcd"), batch("efgh")
    mixed = left[:2] + right[2:]
    assert [r.first for r in mixed] == [r.first for r in left]
    with pytest.raises(ValueError):
        audit(mixed, observations(mixed))


def test_reordering_observations_is_allowed_but_reordering_assignments_is_not():
    ledger = batch("abcd")
    logs = observations(ledger)
    assert audit(ledger, dict(reversed(logs.items()))) == audit(ledger, logs)
    # Keep the sequence of first arms identical while swapping two pairs.
    i, j = [i for i, r in enumerate(ledger) if r.first == "A"]
    rows = list(ledger)
    rows[i], rows[j] = rows[j], rows[i]
    with pytest.raises(ValueError):
        audit(tuple(rows), logs)


def test_changing_both_first_arms_preserves_balance_but_breaks_the_registration():
    ledger = register()
    swapped = tuple(replace(r, first="B" if r.first == "A" else "A") for r in ledger)
    with pytest.raises(ValueError):
        audit(swapped, observations(ledger))


@pytest.mark.parametrize("change", [
    {"seconds": 120}, {"tokens": 999}, {"cost": 30}, {"retries": 3},
    {"host": "other-client"}, {"model_version": "new-model"}, {"reasoning": "high"},
    {"family": "other-task"}, {"network": "online"}, {"tool_policy": "other-tools"},
    {"device": "accelerator"}, {"startup": "warm"},
])
def test_rewriting_every_probe_and_log_cannot_change_the_registered_conditions(change):
    ledger = batch("ab")
    other = batch("ab", conditions=replace(COND, **change))
    # The alternative stratum is valid by itself. Keep the old registration
    # and replace all pairs, including the first A probe that supplied the cap.
    assert audit(other, observations(other))["comparable"]
    rewritten = tuple(replace(row, pair=new.pair) for row, new in zip(ledger, other))
    with pytest.raises(ValueError):
        audit(rewritten, observations(rewritten))


@pytest.mark.parametrize("edited", [
    replace(P, key="new-pair"),
    replace(P, card=replace(P.card, key="new-card")),
    replace(P, card=replace(P.card, rules=(Rule("changed", "fact", (HERE, THERE)),))),
    replace(P, a=replace(P.a, workspace="new-workspace")),
    replace(P, b=replace(P.b, history="new-history")),
    replace(P, a=replace(P.a, cache="new-cache")),
    replace(P, b=replace(P.b, route=(HERE,))),
    replace(P, ancestry=(source("additional-source"),)),
])
def test_individually_eligible_substitutions_cannot_replace_an_assignment(edited):
    original, second = register()
    replacement = register(edited)[0]
    rows = (replace(original, pair=replacement.pair), second)
    with pytest.raises(ValueError):
        audit(rows, observations(rows))


def test_missing_observations_keep_the_registered_denominator_and_time_bounds():
    ledger = register()
    answer = Trial((Event(15, True, False),))
    logs = observations(ledger, {("x", "B"): answer})
    del logs["y", "B"]
    report = audit(ledger, logs)
    assert report["pairs"] == 2 and not report["comparable"]
    assert report["missing"] == [("y", "B")]
    assert report["contaminated"] == report["failed_audits"] == []
    assert report["outcomes"]["y", "B"].wait == (0, 60)
    assert report["completion_delta"] == (0.5, 1)
    assert report["wait_delta"] == (-52.5, -22.5)

    # Even losing all logs is different from losing the assignments.
    absent = audit(ledger, {})
    assert len(absent["missing"]) == 4 and absent["pairs"] == 2
    assert absent["completion_delta"] == (-1, 1)
    assert absent["wait_delta"] == (-60, 60)
    with pytest.raises(ValueError):
        audit(ledger[:1], {})


def test_persisted_rows_verify_independently_of_process_and_hash_seed():
    ledger = register()
    # Serialize each locally constructed fixture separately, so even the
    # registration common to both rows is reconstructed as distinct objects.
    payload = [pickle.dumps(r) for r in ledger]
    restored = tuple(pickle.loads(data) for data in payload)
    assert restored == ledger
    assert restored[0].registration is not restored[1].registration
    logs = observations(ledger, {("y", "A"): Trial((Event(60, True, False),))})
    code = """
import pickle
import sys
from inferrsi.benchmark.paired_agent.audit import audit

payload, logs = pickle.loads(sys.stdin.buffer.read())
ledger = tuple(pickle.loads(data) for data in payload)
print(audit(ledger, logs)["completion_delta"])
"""
    for seed in ("1", "23"):
        run = subprocess.run(
            [sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": seed},
            input=pickle.dumps((payload, logs)), capture_output=True, check=True, timeout=30,
        )
        assert run.stdout.strip() == b"(-0.5, -0.5)"


def test_unregistered_ledger_cannot_supply_its_own_size_or_deadline():
    ledger = register()
    legacy = tuple(Assignment(r.pair, r.first) for r in ledger)
    for rows in ((), legacy, (legacy[0], ledger[1]), (ledger[0], legacy[1])):
        with pytest.raises(ValueError, match="registration|ledger"):
            audit(rows, {})


def test_registration_cannot_be_reused_with_incomplete_or_unverified_material():
    first, second = register()
    bad_task = replace(P.card.task, data=b"changed task with original pin")
    missing = replace(P.b.probe, copies=())
    for pair in (replace(P, card=replace(P.card, task=bad_task)),
                 replace(P, b=replace(P.b, probe=missing))):
        with pytest.raises(ValueError):
            audit((replace(first, pair=pair), second), {})


@pytest.mark.parametrize("change", [
    {"size": 4}, {"seed": 23}, {"pin": digest(b"other registration")},
    {"conditions": replace(COND, seconds=30)},
])
def test_replacing_the_same_metadata_on_all_rows_is_detected(change):
    ledger = register()
    registration = replace(ledger[0].registration, **change)
    edited = tuple(replace(row, registration=registration) for row in ledger)
    with pytest.raises(ValueError):
        audit(edited, observations(edited))


def test_same_order_from_different_seeds_does_not_allow_cross_batch_splicing():
    ledger = batch("ab", seed=17)
    other = batch("ab", seed=0)
    assert [r.first for r in ledger] == [r.first for r in other]
    assert ledger != other
    with pytest.raises(ValueError):
        audit((ledger[0], other[1]), observations(ledger))


def test_installation_cannot_change_in_lockstep_with_all_its_endpoint_probes():
    ledger = register()
    changed = replace(PLUGIN, revision="other-revision")
    rows = []
    for row in ledger:
        b = row.pair.b
        new_b = replace(b, probe=replace(b.probe, copies=(changed,)))
        rows.append(replace(row, pair=replace(row.pair, b=new_b)))
    with pytest.raises(ValueError):
        audit(tuple(rows), observations(rows))


def test_shared_source_lineage_binds_content_and_survives_reconstruction():
    parent = source("ancestor")
    shared = source("summary", (parent, parent))
    separate = source("summary", (source("ancestor"), source("ancestor")))
    first = register(replace(P, ancestry=(shared,)))
    second = register(replace(P, ancestry=(separate,)))
    assert first == second
    assert audit(second, observations(first))["comparable"]

    revised = replace(parent, revision="r2")
    changed = replace(shared, parents=(revised, parent))
    edited = (replace(first[0], pair=replace(P, ancestry=(changed,))), first[1])
    with pytest.raises(ValueError):
        audit(edited, observations(first))


def test_deep_and_shared_ancestry_does_not_expand_every_source_path():
    root = source("root")
    for index in range(400):
        parents = (root, root) if index % 32 == 0 else (root,)
        root = source(f"level{index}", parents)
    ledger = register(replace(P, ancestry=(root,)))
    assert audit(ledger, observations(ledger))["comparable"]
