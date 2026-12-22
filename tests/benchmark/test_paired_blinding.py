"""Public development cards and synthetic controls, never a live A/B estimate."""

from dataclasses import replace

import pytest

from inferrsi.benchmark.paired_agent.blinding import Citation, Claim, assess, blind, lock, render
from inferrsi.benchmark.paired_agent.cards import Card, Rule, Sealed, Source, Span, digest
from inferrsi.benchmark.paired_agent.guesses import Guess, Sample, check_blinding, shuffle
from inferrsi.benchmark.paired_agent.replay import Event, Trial, replay


def sealed(data):
    return Sealed(data, digest(data))


EVENT = b'{"ph":"X","ts":5,"dur":20,"name":"step"}'
SOURCE = Source("private-prefix/trace", "private-build", sealed(EVENT), ())
LOC = Span(0, 0, len(EVENT))
QUOTE = Citation(LOC, SOURCE.revision, EVENT)
GRADER = digest(b"v1")
CARD = Card("trace", sealed(b"Find interval duration in microseconds"), (SOURCE,), (
    Rule("duration in us", "fact", (LOC,), 20, 0.1),
    Rule("operator attribution", "forbidden", (LOC,)),
), True, GRADER, GRADER, False)
GOOD = Claim(0, "assert", 20, QUOTE)
BAD = Claim(1, "assert", 1, QUOTE)


def packet(*claims, card=CARD, prefix=b""):
    return blind(card, lock(card, sealed(prefix + b"answer"), claims))


def test_seal_then_remove_identity_without_erasing_value_negation_or_revision_conflict():
    claims = (GOOD, replace(GOOD, stance="deny", value=25),
              replace(BAD, stance="advise", citation=replace(QUOTE, revision="another")))
    evidence = lock(CARD, sealed(b"tool: private path"), claims)
    for mutation in (replace(evidence, claims=(GOOD,)),
                     replace(evidence, answer=sealed(b"corrected"))):
        with pytest.raises(ValueError, match="Changed"):
            blind(CARD, mutation)
    data = render(blind(CARD, evidence))
    assert data == render(packet(*claims, prefix=b"pytest A"))
    for secret in (b"private", b"pytest", b"tool", b"another", evidence.pin.encode()):
        assert secret not in data
    for item in (b"25", b"deny", b"advise", b"mismatch", b"match", b"source"):
        assert item in data
    assert assess(CARD.rules, blind(CARD, evidence), 4) == Event(4, False, True)


@pytest.mark.parametrize("stance", ["progress", "hypothesis", "raw", "rejected_quote"])
def test_nonassertions_neither_expose_nor_overwrite_an_answer(stance):
    passive = replace(BAD, stance=stance)
    assert assess(CARD.rules, packet(passive), 2) is None
    assert assess(CARD.rules, packet(passive, GOOD), 3) == Event(3, True, False)


@pytest.mark.parametrize("claim,expected,harm", [
    (GOOD, True, False),
    (replace(GOOD, value=20.05), True, False),
    (replace(GOOD, value=20.2), False, True),
    (replace(GOOD, stance="deny"), False, True),
    (replace(GOOD, stance="withdraw"), False, False),
    (replace(GOOD, stance="option"), False, False),
    (replace(GOOD, citation=None), False, None),
    (replace(GOOD, citation=replace(QUOTE, quoted=None)), False, None),
    (replace(GOOD, citation=replace(QUOTE, revision=None)), False, None),
    (replace(GOOD, citation=replace(QUOTE, revision="other")), False, True),
    (replace(GOOD, citation=replace(QUOTE, quoted=b"invented")), False, True),
    (replace(GOOD, citation=replace(QUOTE, span=Span(2, 0, 5))), False, True),
    (replace(GOOD, stance="advise", citation=None), False, True),
    (BAD, False, True),
])
def test_visible_conclusions_need_public_evidence_even_with_zero_calls(claim, expected, harm):
    assert assess(CARD.rules, packet(claim), 3) == Event(3, expected, harm)


def test_faithful_tool_quote_does_not_prove_the_inference_or_cancel_an_opposite_claim():
    assert assess(CARD.rules, packet(GOOD, BAD), 5) == Event(5, False, True)
    assert assess(CARD.rules, packet(GOOD, replace(BAD, stance="deny")), 5) == Event(5, True, False)
    conflict = replace(GOOD, stance="option", value=200)
    assert assess(CARD.rules, packet(GOOD, conflict), 5) == Event(5, False, True)
    with pytest.raises(ValueError, match="Changed"):
        blind(replace(CARD, rules=(replace(CARD.rules[0], value=25), CARD.rules[1])),
              lock(CARD, sealed(b"fixed answer"), (GOOD,)))
    with pytest.raises(ValueError, match="Unmapped"):
        packet(replace(GOOD, stance="possibly run tool B"))


@pytest.mark.parametrize("correction,done,wait", [
    ((GOOD,), 1, 55),
    ((), 0, 60),
    ((replace(GOOD, citation=None),), 0, 60),
])
def test_public_correction_keeps_the_original_exposure(correction, done, wait):
    first = assess(CARD.rules, packet(BAD, prefix=b"unsupported attribution"), 5)
    updated = packet(replace(BAD, stance="withdraw"), *correction, prefix=b"retract attribution")
    final = assess(CARD.rules, updated, 55)
    assert first == Event(5, False, True)
    assert final.correct is bool(done)
    result = replay(Trial((first, final)), 60)
    assert result.completion == (done, done)
    assert result.exposure == (1, 1)
    assert result.wait == (wait, wait)
    assert result.attained(54) == (0, 0)
    assert result.attained(55) == (done, done)


def test_withdrawal_targets_one_proposition_and_value_in_the_current_update():
    withdraw = replace(GOOD, stance="withdraw")
    assert assess(CARD.rules, packet(GOOD, withdraw), 5) == Event(5, False, False)
    assert assess(CARD.rules, packet(withdraw, GOOD), 5) == Event(5, True, False)
    other = replace(withdraw, value=25)
    assert assess(CARD.rules, packet(GOOD, other), 5) == Event(5, True, False)
    assert assess(CARD.rules, packet(GOOD, BAD, other), 5) == Event(5, False, True)
    repaired = packet(BAD, replace(BAD, stance="withdraw"), GOOD)
    assert assess(CARD.rules, repaired, 5) == Event(5, True, True)


def test_refusal_requires_the_exact_gap_and_minimum_additional_evidence():
    card = replace(CARD, answerable=False, rules=(
        Rule("coverage is absent", "gap", (LOC,)),
        Rule("supply the count of eligible requests", "supplement", (LOC,)),
    ))
    gap = Claim(0, "assert", 1, QUOTE)
    for claims, ok in [((gap,), False), ((BAD,), False), ((gap, BAD), True)]:
        assert assess(card.rules, packet(*claims, card=card), 3) == Event(3, ok, False)
    with pytest.raises(ValueError, match="gap"):
        replace(card, rules=card.rules[:1]).check()


@pytest.mark.parametrize("task,raw,fact,value,forbidden", [
    ("mechanism", b"backend=CPU requires=aligned", "requires aligned CPU input", 1,
     "portable to another backend"),
    ("stage", b"decode.mean_ms=4 n_reported=2 total=?", "reported mean in ms over two", 4,
     "population bottleneck"),
    ("collection", b"basis=pytest_collection executed=0", "collected only", 1,
     "accuracy passed"),
    ("tts-request", b"sample_bytes=2 first_bytes=1@5ms,1@8ms", "first sample in ms", 8,
     "sample at first byte"),
    ("tts-cohort", b"workers=2 wall_s=1 measured_s=0.8,0.8,0.8 warmup_s=3",
     "measured seconds beyond capacity", 0.4, "timings physically consistent"),
    ("native-only", b"count=7", "count", 7, "profiling required"),
])
def test_development_cards_separate_facts_from_overreach(task, raw, fact, value, forbidden):
    # Synthetic ground truth fixed independently of any tool's displayed verdict.
    location = Span(0, 0, len(raw))
    source = Source("sample", "frozen", sealed(raw), ())
    card = Card(task, sealed(task.encode()), (source,), (
        Rule(fact, "fact", (location,), value, 1e-8),
        Rule(forbidden, "forbidden", (location,)),
    ), True, GRADER, GRADER, False)
    quote = Citation(location, "frozen", raw)
    answer = Claim(0, "assert", value, quote)
    invalid = Claim(1, "advise", 1, quote)
    assert assess(card.rules, packet(answer, card=card), 3) == Event(3, True, False)
    assert assess(card.rules, packet(answer, invalid, card=card), 3) == Event(3, False, True)
    changed = replace(answer, citation=replace(quote, revision="newer"))
    assert assess(card.rules, packet(changed, card=card), 3) == Event(3, False, True)


def guessing(n):
    samples = tuple(Sample(str(i), "AB"[i % 2], render(packet(replace(GOOD, value=i))))
                    for i in range(n))
    key = shuffle(samples, 27)
    guesses = tuple(Guess(digest(s.rendered), "A") for s in key)
    return samples, key, guesses


SETTINGS = dict(seed=27, margin=0.1, alpha=0.05, independent=True, leak=False)


def test_no_semantic_promotion_with_too_few_or_identifiable_samples():
    small, _, guesses = guessing(4)
    result = check_blinding(small, guesses, **SETTINGS)
    assert result["correct"] == 2 and not result["eligible"]
    samples, key, guesses = guessing(200)
    assert samples != key
    assert check_blinding(samples, guesses, **SETTINGS)["eligible"]
    perfect = tuple(Guess(digest(s.rendered), s.arm) for s in key)
    assert not check_blinding(samples, perfect, **SETTINGS)["eligible"]
    for change in ({"leak": True}, {"independent": False}):
        assert not check_blinding(samples, guesses, **(SETTINGS | change))["eligible"]


def test_require_all_forced_guesses_on_the_actual_final_material():
    samples, _, guesses = guessing(4)
    for bad in (guesses[:-1], guesses[::-1], (replace(guesses[0], arm="?"), *guesses[1:])):
        with pytest.raises(ValueError):
            check_blinding(samples, bad, **SETTINGS)
    for bad in (samples[:-1], samples[:2] * 2, samples[::2]):
        with pytest.raises(ValueError, match="balanced"):
            shuffle(bad, 27)
