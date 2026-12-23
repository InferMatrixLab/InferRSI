"""Synthetic contract data, not a hardware result."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from inferrsi.harness.manager.stream_pool import admission
from inferrsi.harness.manager.stream_pool.admission import (
    Ledger,
    MissingEvidence,
    Violation,
    check,
    prepare,
)
from inferrsi.harness.records.artifact_primitives import file_lock, sha256
from inferrsi.harness.records.stream_pool import candidates


def _request(prompt):
    return dict(prompt=prompt, tokens=[9], priority=0, arrival_time=1.0)


def _case(**changes):
    return dict(id="test", trigger="chunk", policy="priority", budget=4, slots=2, block_size=2,
                max_steps=4, capacity=4, seed=0, requests={"A": _request([1, 2, 3])}) | changes


def _event(batch, stage, **changes):
    event = dict(case="test", batch=batch, stage=stage, blocks={}, refs={}, free=4,
                 pending=False, aborted=[], confirmation=None)
    if stage == "drained":
        event.update(live=[], reset=True, restored=_inventory())
    if stage != "schedule":
        event.update(emitted={}, outputs={"A": [9]}, states={"A": "length"})
    return event | changes


def _inventory():
    return dict(usable=[1, 2, 3, 4], reserved=[0], free=4)


def _single():
    return _schedule(rows={"A": dict(start=0, prompt=[1, 2], added=[1])})


def _schedule(**changes):
    return _event(1, "schedule", initial=_inventory(),
                  rows={"A": dict(start=0, prompt=[1, 2, 3], added=[1])},
                  counts={"A": 2}, computed={"A": 2}, waiting=[], admitted=["A"],
                  preempted=[], total=2, blocks={"A": [1]}, refs={"1": 1}, free=3) | changes


def _output(**changes):
    return _event(1, "output", emitted={}, outputs={"A": []}, states={"A": "active"}, cancel=None,
                  blocks={"A": [1]}, refs={"1": 1}, free=3) | changes


class Channel:
    def __init__(self, *events):
        self.events = iter(events)
        self.commands = []

    def receive(self):
        return next(self.events)

    def send(self, value):
        self.commands.append(value)


def test_feedback_is_withheld_until_prefix_and_blocks_are_checked():
    channel = Channel(
        {}, _schedule(), _output(),
        _schedule(batch=2, counts={"A": 1}, total=1, computed={"A": 3}, admitted=[],
                  rows={"A": dict(start=2, cursor=0, added=[2])},
                  blocks={"A": [1, 2]}, refs={"1": 1, "2": 1}, free=2),
        _event(2, "output", emitted={"A": [[9], "length"]}, outputs={"A": [9]}, cancel=None),
        _event(2, "drained", live=[]),
    )
    row, = check(channel, [_case()], {})["cases"]
    assert row["verdict"] == "PASS"
    assert "tokens" not in channel.commands[0]["requests"]["A"]
    assert channel.commands[1:] == [
        {"tokens": {"A": []}, "cancel": None}, True,
        {"tokens": {"A": [9]}, "cancel": None}, True,
    ]


@pytest.mark.parametrize("bad", [{"outputs": {"A": [9]}}, {"emitted": {"A": [[9], None]}}])
def test_chunk_refuses_either_early_cursor_or_delivery(bad):
    channel = Channel({}, _schedule(), _output(**bad))
    row, = check(channel, [_case()], {})["cases"]
    assert (row["verdict"], row["reason"], row["request"], row["batch"]) == (
        "FAIL", "early_output", "A", 1,
    )
    assert channel.commands[-1] is None


def _cancelled(**changes):
    return _event(1, "output", cancel="A", aborted=["A"], states={"A": "abort"},
                  outputs={"A": []}, confirmation=dict(state="abort", live=[],
                                                       blocks={}, refs={}, free=4)) | changes


def test_cancel_after_schedule_before_feedback():
    case = _case(trigger="cancel", cancel="A", requests={"A": _request([1, 2])})
    for leak in (False, True):
        output = _cancelled(outputs={"A": [9] if leak else []})
        channel = Channel({}, _single(), output,
                          _event(1, "drained", states={"A": "abort"}, outputs={"A": []}))
        row, = check(channel, [case], {})["cases"]
        assert channel.commands[1] == {"tokens": {"A": [9]}, "cancel": "A"}
        if leak:
            assert row["reason"] == "output_after_cancel"
        else:
            assert row["verdict"] == "PASS"


def test_missing_abort_acknowledgement_is_not_a_success():
    case = _case(trigger="cancel", cancel="A", requests={"A": _request([1, 2])})
    output = _event(1, "output", emitted={}, cancel="A", outputs={"A": []})
    events = Channel({}, _single(), output)
    row, = check(events, [case], {})["cases"]
    assert row["verdict"] == "INCONCLUSIVE" and row["reason"] == "unconfirmed cancellation"


@pytest.mark.parametrize("key", ["aborted", "confirmation", "refs", "free", "states", "blocks"])
def test_late_output_needs_a_complete_cancellation_witness(key):
    case = _case(trigger="cancel", cancel="A", requests={"A": _request([1, 2])})
    reply = _cancelled(emitted={"A": [[9], None]})
    del reply[key]
    result, = check(Channel({}, _single(), reply), [case], {})["cases"]
    assert result["verdict"] == "INCONCLUSIVE"


@pytest.mark.parametrize("mode", ["ignored", "still_live", "wrong_status", "late"])
def test_only_confirmed_cancellation_can_witness_a_late_delivery(mode):
    case = _case(trigger="cancel", cancel="A", requests={"A": _request([1, 2])})
    reply = _cancelled(emitted={"A": [[9], None]})
    if mode == "ignored":
        reply["aborted"] = []
    elif mode == "still_live":
        reply["confirmation"]["live"] = ["A"]
    elif mode == "wrong_status":
        reply["confirmation"]["state"] = "length"
    row, = check(Channel({}, _single(), reply), [case], {})["cases"]
    if mode == "late":
        assert (row["verdict"], row["reason"]) == ("FAIL", "output_after_cancel")
    else:
        assert row["verdict"] == "INCONCLUSIVE"


@pytest.mark.parametrize("row", [None, [[], None], [[True], None], [[], False]])
@pytest.mark.parametrize("cancel", [False, True])
def test_empty_or_malformed_output_cannot_certify_a_fault(row, cancel):
    case = (_case(trigger="cancel", cancel="A", requests={"A": _request([1, 2])})
            if cancel else _case())
    reply = _cancelled() if cancel else _output()
    reply["emitted"] = {"A": row}
    channel = Channel({}, _single() if cancel else _schedule(), reply)
    result, = check(channel, [case], {})["cases"]
    assert result["reason"] not in ("early_output", "output_after_cancel")
    assert result["verdict"] == ("FAIL" if row == [[], None] else "INCONCLUSIVE")


@pytest.mark.parametrize("missing", ["refs", "free"])
def test_incomplete_alias_and_early_frames_cannot_certify_a_fault(missing):
    reply = _output(outputs={"A": [9]})
    del reply[missing]
    row, = check(Channel({}, _schedule(), reply), [_case()], {})["cases"]
    assert row["verdict"] == "INCONCLUSIVE"
    schedule = _schedule(blocks={"A": [1, 1]}, computed={"A": 3}, counts={"A": 3}, total=3,
                         rows={"A": dict(start=0, added=[1, 1], prompt=[1, 2, 3])})
    del schedule[missing]
    with pytest.raises(MissingEvidence):
        Ledger(_case()).schedule(schedule)


@pytest.mark.parametrize("changes", [{"start": 1}, {"added": [2]}, {"prompt": [1, 2, 4]}])
def test_initial_runner_row_must_agree_with_actual_work(changes):
    event = _schedule()
    event["rows"]["A"].update(changes)
    with pytest.raises(Violation, match="runner_mapping"):
        Ledger(_case()).schedule(event)


@pytest.mark.parametrize("changes", [{"start": 1}, {"cursor": 1}, {"added": [1]}])
def test_runner_delta_must_extend_the_verified_table(changes):
    ledger = Ledger(_case())
    ledger.accept(_output(), ledger.schedule(_schedule()))
    packet = _schedule(batch=2, counts={"A": 1}, total=1, computed={"A": 3}, admitted=[],
                       rows={"A": dict(start=2, cursor=0, added=[2]) | changes},
                       blocks={"A": [1, 2]}, refs={"1": 1, "2": 1}, free=2)
    with pytest.raises(Violation, match="runner_mapping"):
        ledger.schedule(packet)


@pytest.mark.parametrize("block", [0, 999])
def test_count_conservation_cannot_authorize_reserved_or_absent_blocks(block):
    event = _schedule(blocks={"A": [block]}, refs={str(block): 1})
    event["rows"]["A"]["added"] = [block]
    with pytest.raises(Violation, match="invalid_block"):
        Ledger(_case()).schedule(event)


def _physical(**changes):
    return dict(free_ids=[1, 2, 3, 4], linked=True, cached_ids=[]) | changes


@pytest.mark.parametrize("changes,reason", [
    ({"refs": {"1": -1}}, "double_release"),
    ({"free_ids": [2, 2, 4]}, "double_release"),
    ({"free_ids": [2, 3]}, "free_queue_leak"),
    ({"free_ids": [1, 3, 4]}, "free_queue_leak"),
    ({"free_ids": [2, 3, 0]}, "free_queue_leak"),
    ({"linked": False}, "free_queue_links"),
    ({"cached_ids": [1, 1]}, "invalid_cache_inventory"),
    ({"cached_ids": [0]}, "invalid_cache_inventory"),
    ({"cached_ids": [2]}, "stale_cache"),
])
def test_balanced_counts_do_not_certify_physical_inventory(changes, reason):
    initial = _inventory() | _physical()
    schedule = _schedule(initial=initial) | _physical(free_ids=[2, 3, 4], cached_ids=[1])
    channel = Channel({}, schedule | changes)
    row, = check(channel, [_case(physical=True)], {})["cases"]
    assert (row["verdict"], row["reason"]) == ("FAIL", reason)
    assert channel.commands[1:] == [None]


@pytest.mark.parametrize("changes,reason", [
    ({"cached_ids": [1]}, "cache_not_restored"),
    ({"free_ids": [1, 2, 3]}, "free_queue_leak"),
    ({"linked": False}, "free_queue_links"),
])
def test_reset_rechecks_actual_queue_and_cache(changes, reason):
    initial = _inventory() | _physical()
    schedule = _single() | _physical(free_ids=[2, 3, 4], cached_ids=[1]) | dict(initial=initial)
    output = _event(1, "output", emitted={"A": [[9], "length"]}, cancel=None)
    drained = _event(1, "drained", restored=initial | changes)
    channel = Channel({}, schedule, output | _physical(cached_ids=[1]),
                      drained | _physical(cached_ids=[1]))
    case = _case(trigger="order", first="A", requests={"A": _request([1, 2])}, physical=True)
    row, = check(channel, [case], {})["cases"]
    assert (row["verdict"], row["reason"]) == ("FAIL", reason)
    assert channel.commands[-1] is True


@pytest.mark.parametrize("changes,reason", [
    ({"first": "B"}, "first_admission"),
    ({"budget": 1}, "batch_budget"),
])
def test_order_and_budget_checks_precede_feedback(changes, reason):
    case = _case(requests={"A": _request([1, 2, 3]), "B": _request([3, 4])}, **changes)
    channel = Channel({}, _schedule(waiting=["B"]))
    row, = check(channel, [case], {})["cases"]
    assert (row["verdict"], row["reason"]) == ("FAIL", reason)
    assert channel.commands[1:] == [None]


def test_chunk_progress_cannot_rewind_even_if_runner_and_scheduler_agree():
    ledger = Ledger(_case())
    ledger.accept(_output(), ledger.schedule(_schedule()))
    rewind = _schedule(batch=2, counts={"A": 1}, total=1, admitted=[],
                       rows={"A": dict(start=1, cursor=0, added=[])})
    with pytest.raises(Violation, match="prefix_discontinuity"):
        ledger.schedule(rewind)


@pytest.mark.parametrize("changes,reason", [
    ({"states": {"A": "error"}}, "request_state"),
    ({"emitted": {"A": [[9], "error"]}}, "delivery_mismatch"),
])
def test_correct_tokens_do_not_hide_an_unexpected_terminal_reason(changes, reason):
    ledger = Ledger(_case(requests={"A": _request([1, 2])}))
    event = _event(1, "output", cancel=None, emitted={"A": [[9], "length"]}) | changes
    with pytest.raises(Violation, match=reason):
        ledger.accept(event, ledger.schedule(_single()))


@pytest.mark.parametrize("changes,reason", [
    ({"outputs": {"A": [9]}}, "drain_output"),
    ({"emitted": {"A": [[9], None]}}, "drain_output"),
    ({"states": {"A": "active"}}, "request_state"),
    ({"reset": False}, "cache_not_restored"),
    ({"restored": _inventory() | {"free": 3}}, "cache_not_restored"),
    ({"restored": _inventory() | {"usable": [1, 2, 3, 7]}}, "cache_not_restored"),
])
def test_drain_checks_late_tokens_and_restoration(changes, reason):
    case = _case(trigger="cancel", cancel="A", requests={"A": _request([1, 2])})
    final = _event(1, "drained", outputs={"A": []}, states={"A": "abort"}) | changes
    channel = Channel({}, _single(), _cancelled(), final)
    row, = check(channel, [case], {})["cases"]
    assert (row["verdict"], row["reason"]) == ("FAIL", reason)
    assert channel.commands[-1] is True


@pytest.mark.parametrize("fault", [None, "alias", "different", "overwrite", "reclaim"])
def test_shared_prefix_requires_valid_prior_content_and_exclusive_writes(fault):
    prefix = [1, 4] if fault == "different" else [1, 2]
    tail = {"alias": 2, "overwrite": 1}.get(fault, 3)
    ledger = Ledger(_case(requests={
        "A": _request([1, 2, 3]), "B": _request(prefix + [5]) | {"tokens": [9, 10]},
    }))
    feedback = ledger.schedule(_schedule(waiting=["B"]))
    ledger.accept(_output(outputs={"A": [], "B": []}, states={"A": "active", "B": "waiting"}),
                  feedback)
    packet = _schedule(
        batch=2, counts={"A": 1, "B": 1}, computed={"A": 3, "B": 3}, admitted=["B"],
        rows={"A": dict(start=2, added=[2], cursor=0),
              "B": dict(start=2, added=[1, tail], prompt=ledger.requests["B"]["prompt"])},
        blocks={"A": [1, 2], "B": [1, tail]},
        refs={"1": 2, "2": 1, "3": 1}, free=1,
    )
    if fault in ("alias", "different", "overwrite"):
        reason = "shared_prefix_write" if fault == "overwrite" else "block_alias"
        with pytest.raises(Violation, match=reason):
            ledger.schedule(packet)
        return
    feedback = ledger.schedule(packet)
    assert feedback == {"A": [9], "B": [9]}
    assert "shared_prefix" in ledger.coverage
    output = _output(
        batch=2, emitted={"A": [[9], "length"], "B": [[9], None]},
        outputs={"A": [9], "B": [9]}, states={"A": "length", "B": "active"},
        blocks={"B": [1, 3]}, refs={"1": 1, "3": 1}, free=2,
    )
    if fault == "reclaim":
        with pytest.raises(Violation, match="active_block_reclaimed"):
            ledger.accept(output | {"refs": {"3": 1}, "free": 3}, feedback)
    else:
        ledger.accept(output, feedback)
        assert "shared_release" in ledger.coverage


@pytest.mark.parametrize("changes, reason", [
    ({"refs": {"1": 2}}, "block_accounting"),
    ({"free": 2}, "block_accounting"),
    ({"total": 3}, "batch_budget"),
    ({"computed": {"A": 3}, "rows": {"A": dict(start=1, prompt=[1, 2, 3], added=[1])}},
     "unaligned_prefix"),
    ({"counts": {"A": 1}, "total": 1, "computed": {"A": 3},
      "rows": {"A": dict(start=2, prompt=[1, 2, 3], added=[1, 2])},
      "blocks": {"A": [1, 2]}}, "invalid_cached_prefix"),
])
def test_rejects_inconsistent_schedule_before_feedback(changes, reason):
    channel = Channel({}, _schedule(**changes))
    row, = check(channel, [_case()], {})["cases"]
    assert (row["verdict"], row["reason"]) == ("FAIL", reason)
    assert channel.commands[1:] == [None]


@pytest.mark.parametrize("changes", [
    {"total": True}, {"batch": 2}, {"preempted": ["A"]}, {"computed": {}}, {"case": "other"},
    {"admitted": []}, {"admitted": ["B"]}, {"refs": {"1": True}}, {"rows": {}},
])
def test_missing_or_unbound_witness_stays_inconclusive(changes):
    channel = Channel({}, _schedule(**changes))
    row, = check(channel, [_case()], {})["cases"]
    assert row["verdict"] == "INCONCLUSIVE"
    assert channel.commands[-1] is None


def test_load_identity_missing_trigger_and_incomplete_drain():
    with pytest.raises(MissingEvidence, match="source"):
        check(Channel({"cpu": 1}), [_case()], {"cpu": True})
    for live in ([], ["A"]):
        channel = Channel({}, _single(),
                          _event(1, "output", emitted={"A": [[9], "length"]},
                                 outputs={"A": [9]}, cancel=None),
                          _event(1, "drained", live=live))
        row, = check(channel, [_case(requests={"A": _request([1, 2])})], {})["cases"]
        assert row["verdict"] == "INCONCLUSIVE"
        assert row["reason"] == ("outstanding requests" if live else "trigger not exercised")
        assert row.get("drained", False) is (not live)


@pytest.mark.parametrize("allow,live,ran_next", [
    (True, [], True), (False, [], False), (True, ["A"], False),
])
def test_only_a_verified_drain_can_continue_an_untriggered_case(allow, live, ran_next):
    case = _case(allow_untriggered=allow, requests={"A": _request([1, 2])})
    output = _event(1, "output", emitted={"A": [[9], "length"]}, cancel=None)
    events = Channel({}, _single(), output, _event(1, "drained", live=live),
                     _single() | {"case": "order"}, output | {"case": "order"},
                     _event(1, "drained", case="order"))
    cases = [case, case | {"id": "order", "trigger": "order", "first": "A"}]
    rows = check(events, cases, {})["cases"]
    assert rows[0]["verdict"] == "INCONCLUSIVE"
    assert [row["verdict"] for row in rows[1:]] == (["PASS"] if ran_next else [])


@pytest.mark.parametrize("gap,reason", [
    ({"rows": {}}, "missing runner rows"), ({"computed": {}}, "missing computed count"),
])
def test_coverage_gap_does_not_mask_unverified_blocks(gap, reason):
    case = _case(allow_untriggered=True)
    for evidence, expected in [
        ({}, reason),
        ({"blocks": {}, "computed": {}}, "missing active request"),
        ({"blocks": None}, "missing block evidence"),
    ]:
        channel = Channel({}, _schedule(**(gap | evidence)))
        row, = check(channel, [case], {})["cases"]
        assert (row["verdict"], row["reason"]) == ("INCONCLUSIVE", expected)
        assert channel.commands[-1] is None


def test_batch_limit_stops_at_the_last_verified_output():
    case = _case(allow_untriggered=True, max_steps=1)
    channel = Channel({}, _schedule(), _output(),
                      _event(1, "drained", live=["A"], pending=True))
    row, = check(channel, [case], {})["cases"]
    assert (row["verdict"], row["reason"]) == ("INCONCLUSIVE", "batch limit exceeded")
    assert channel.commands[-1] is None
    assert row["trace"][-1]["stage"] == "output"


@pytest.mark.parametrize("expired_at", [None, "schedule", "output", "drained"])
def test_coverage_deadline_applies_to_the_final_batch_and_drain(monkeypatch, expired_at):
    case = _case(allow_untriggered=True, requests={"A": _request([1, 2])},
                 first="A", trigger="order")
    output = _event(1, "output", emitted={"A": [[9], "length"]}, cancel=None)
    channel = Channel({}, _single(), output, _event(1, "drained"))
    limit = {"schedule": 1, "output": 2, "drained": 3, None: 4}[expired_at]
    clock = SimpleNamespace(monotonic=lambda: 1 if len(channel.commands) < limit else 2)
    monkeypatch.setattr(admission, "time", clock)
    row, = check(channel, [case], {}, coverage_deadline=2)["cases"]
    if expired_at is None:
        assert row["verdict"] == "PASS" and row["drained"]
    else:
        assert (row["verdict"], row["reason"]) == ("INCONCLUSIVE", "stage_timeout")
        assert row["trace"][-1]["stage"] == expired_at
        assert channel.commands[-1] is (True if expired_at == "drained" else None)


@pytest.mark.parametrize("changes,reason", [
    ({"blocks": {"A": [0]}, "refs": {"0": 1}}, "invalid_block"),
    ({"blocks": {"A": [999]}, "refs": {"999": 1}}, "invalid_block"),
    ({"refs": {"1": 2}}, "block_accounting"),
    ({"free": 4}, "block_accounting"),
    ({"free_ids": [1, 2, 3]}, "free_queue_leak"),
])
def test_unknown_write_extent_cannot_mask_physical_violations(changes, reason):
    event = _schedule(initial=_inventory() | _physical(), rows={}, computed={})
    channel = Channel({}, event | _physical(free_ids=[2, 3, 4]) | changes)
    row, = check(channel, [_case(allow_untriggered=True, physical=True)], {})["cases"]
    assert (row["verdict"], row["reason"]) == ("FAIL", reason)
    assert channel.commands[1:] == [None]


@pytest.mark.parametrize("missing", ["rows", "computed"])
def test_balanced_refcounts_cannot_hide_alias_during_a_coverage_gap(missing):
    case = _case(allow_untriggered=True, requests={
        "A": _request([1, 2]), "B": _request([3, 4]),
    })
    event = _schedule(counts={"A": 2, "B": 2}, total=4, computed={"A": 2, "B": 2},
                      admitted=["A", "B"], blocks={"A": [1], "B": [1]}, refs={"1": 2},
                      rows={"A": dict(start=0, prompt=[1, 2], added=[1]),
                            "B": dict(start=0, prompt=[3, 4], added=[1])})
    del event[missing]["B"]
    with pytest.raises(Violation, match="block_alias"):
        Ledger(case).schedule(event)


def test_recomputation_cannot_mask_cursor_regression_in_ordinary_cases():
    ledger = Ledger(_case(requests={"A": _request([1, 2]) | {"tokens": [5, 6]}}))
    ledger.outputs["A"] = [5]
    with pytest.raises(Violation, match="invalid_cursor"):
        ledger.schedule(_single())


@pytest.mark.parametrize("change,verdict,reason", [
    ({}, "PASS", None),
    (None, "INCONCLUSIVE", "unverified resume"),
    ({"cursor": 0}, "FAIL", "resume_mapping"),
    ({"resume": [3, 4, 9]}, "FAIL", "resume_mapping"),
    ({"added": [1, 2]}, "FAIL", "runner_mapping"),
    ({"start": 2}, "FAIL", "invalid_cached_prefix"),
    ({"resume": None}, "INCONCLUSIVE", "missing ID list"),
    ({"cursor": True}, "INCONCLUSIVE", "invalid counter"),
])
def test_resume_reconstructs_evicted_prefix_and_retains_outputs(change, verdict, reason):
    case = _case(trigger="resume", capacity=2, allow_untriggered=True, requests={
        "A": _request([1, 2]) | {"tokens": [5, 6]},
        "B": _request([3, 4]) | {"tokens": [7, 8]},
    })
    inventory = dict(usable=[1, 2], reserved=[0], free=2)
    full = dict(initial=inventory, free=0, refs={"1": 1, "2": 1})
    start = _schedule(**full, counts={"A": 2, "B": 2}, total=4, computed={"A": 2, "B": 2},
                      admitted=["A", "B"], blocks={"A": [1], "B": [2]},
                      rows={"A": dict(start=0, prompt=[1, 2], added=[1]),
                            "B": dict(start=0, prompt=[3, 4], added=[2])})
    first = _output(blocks=start["blocks"], refs=full["refs"], free=0,
                    emitted={"A": [[5], None], "B": [[7], None]},
                    outputs={"A": [5], "B": [7]}, states={"A": "active", "B": "active"})
    evict = _schedule(**full, batch=2, counts={"A": 1}, total=1, computed={"A": 3},
                      admitted=[], waiting=["B"], preempted=["B"], blocks={"A": [1, 2]},
                      rows={"A": dict(start=2, cursor=1, added=[2])})
    second = _event(2, "output", cancel=None, free=2, emitted={"A": [[6], "length"]},
                    outputs={"A": [5, 6], "B": [7]}, states={"A": "length", "B": "preempted"})
    row = dict(start=0, cursor=1, added=[2, 1], resume=[3, 4, 7]) | (change or {})
    count = 3 - row["start"]
    resume = _schedule(**full, batch=3, counts={"B": count}, total=count, computed={"B": 3},
                       admitted=[], blocks={"B": [2, 1]}, rows={} if change is None else {"B": row})
    done = dict(free=2, outputs={"A": [5, 6], "B": [7, 8]}, states={"A": "length", "B": "length"})
    third = _event(3, "output", **done, cancel=None, emitted={"B": [[8], "length"]})
    drain = _event(3, "drained", **done, restored=inventory)
    channel = Channel({}, start, first, evict, second, resume, third, drain)
    result, = check(channel, [case], {})["cases"]
    assert result["verdict"] == verdict and result.get("reason") == reason
    assert result["trace"][2]["blocks"]["B"] == [2]
    if verdict == "PASS":
        assert result["coverage"] == ["resume"]
        assert channel.commands[-2]["tokens"] == {"B": [8]}
    else:
        assert channel.commands[-1] is None


@pytest.fixture
def roots(tmp_path):
    pool, work, session, fixture = [tmp_path / name for name in ("pool", "work", "s", "a")]
    for root in (pool, work, session, fixture):
        root.mkdir()
    return pool, (work, session, fixture), {
        "candidate_id": "one", "source_revision": "base", "manifest_id": "task",
    }


def test_manager_accepts_only_the_frozen_source_delta(roots):
    pool, (work, session, _), identity = roots
    for tree in ("original", "candidate"):
        (work / tree).mkdir()
        (work / tree / "compare.py").write_text(tree)
    arguments = (
        pool, work, session, identity, "compare.py",
        sha256(work / "original/compare.py"), sha256(work / "candidate/compare.py"),
    )
    unexpected = work / "candidate/extra.py"
    unexpected.write_text("pass")
    with pytest.raises(MissingEvidence, match="unauthorized"):
        prepare(*arguments, fixture_roots=())
    assert not list(pool.iterdir())
    unexpected.unlink()
    receipt = prepare(*arguments, fixture_roots=())
    assert receipt["S0"]["verified"] and receipt["S1"]["pruned"] is False
    assert receipt["build"]["build"] == "source_only"


def test_registration_is_atomic_idempotent_and_private(roots):
    pool, excluded, data = roots
    first = candidates.register(*roots)
    target = pool / "control/candidates/one/source.json"
    assert first == {**data, "build": "source_only"}
    before = target.stat().st_ino, target.read_bytes()
    assert candidates.register(*roots) == first
    with pytest.raises(ValueError, match="Conflicting"):
        candidates.register(pool, excluded, data | {"manifest_id": "different"})
    with file_lock(pool / "control/candidates.lock"), pytest.raises(BlockingIOError):
        candidates.register(*roots)
    assert before == (target.stat().st_ino, target.read_bytes())
    assert not list(pool.rglob("replay.*"))


def test_registration_rejects_ancestors_and_legacy_control_before_writing(roots):
    pool, excluded, data = roots
    for other in (pool, pool.parent, *excluded):
        with pytest.raises(ValueError):
            candidates.register(pool, (*excluded, other), data)
    assert not list(pool.iterdir())
    control = pool / "control"
    control.mkdir()
    (control / "replay.json").write_bytes(b"untouched")
    with pytest.raises(ValueError):
        candidates.register(*roots)
    assert [p.name for p in control.iterdir()] == ["replay.json"]


def test_registration_rechecks_excluded_root_under_lock(roots, monkeypatch):
    pool, (work, *_), _ = roots

    @contextmanager
    def change(path):
        with file_lock(path):
            work.rename(work.with_name("previous"))
            work.mkdir()
            yield

    monkeypatch.setattr(candidates, "file_lock", change)
    with pytest.raises(ValueError, match="identity changed"):
        candidates.register(*roots)
    assert not (pool / "control/candidates").exists()


def test_retry_cannot_rebind_session_or_follow_a_symbolic_control(roots):
    pool, (_, session, _), _ = roots
    candidates.register(*roots)
    session.rename(session.with_name("old"))
    session.mkdir()
    with pytest.raises(ValueError, match="Conflicting"):
        candidates.register(*roots)
    (pool / "control").rename(pool.parent / "retired")
    (pool / "control").symlink_to(session, target_is_directory=True)
    with pytest.raises(ValueError):
        candidates.register(*roots)
    assert not list(session.iterdir())


@pytest.mark.parametrize("key", [True, "..", "../escape", "a/b", ""])
def test_invalid_ids_never_create_control(roots, key):
    pool, excluded, data = roots
    with pytest.raises(ValueError):
        candidates.register(pool, excluded, data | {"candidate_id": key})
    assert not list(pool.iterdir())
