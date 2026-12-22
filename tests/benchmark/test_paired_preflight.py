"""All records are synthetic. A Probe is a fixture, never a client certification."""

from dataclasses import replace

import pytest

from inferrsi.benchmark.paired_agent.audit import Observation, audit
from inferrsi.benchmark.paired_agent.cards import Card, Rule, Sealed, Source, Span, digest
from inferrsi.benchmark.paired_agent.preflight import (
    Arm,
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
