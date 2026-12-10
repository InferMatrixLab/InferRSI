"""Lane attempt budgets. Costs in these tests are plan fields, not campaign gates."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from inferrsi.harness.manager._round_budget import (
    BudgetError,
    LaneKey,
    admit_attempt,
    admit_from_path,
    advance,
    attempt_plan_digest,
    empty_ledger,
    ensure_open,
    parse_deadline,
    seconds_remaining,
)

ROUND = "a" * 64
WHEN = datetime(2026, 10, 30, tzinfo=timezone.utc)


def _plan(path, *, cap=2, worst=1, deadline="2099-01-01T00:00:00+00:00"):
    document = {
        "round_digest": ROUND,
        "lanes": [
            {
                "id": "L1",
                "cap": cap,
                "per_attempt_worst_case": worst,
                "deadline_utc": deadline,
            }
        ],
    }
    path.write_text(json.dumps(document), encoding="utf-8")
    return document


def test_retry_with_budget_remaining_keeps_both_charges(tmp_path):
    plan = _plan(tmp_path / "round-plan.json", cap=2, worst=1)
    ledger = empty_ledger(ROUND, "L1", cap=2)
    first, binding = admit_from_path(tmp_path / "round-plan.json", ledger, "L1", WHEN)
    cancelled = advance(first, binding, "cancelled")
    second, _ = admit_from_path(tmp_path / "round-plan.json", cancelled, "L1", WHEN)
    assert second.charged == 2
    assert len(second.entries) == 2
    assert second.entries[0].phase == "cancelled"
    assert second.entries[1].phase == "reserved"
    assert attempt_plan_digest(ROUND, "L1", 1) != attempt_plan_digest(ROUND, "L1", 2)
    assert plan["round_digest"] == ROUND


def test_exhausted_budget_rejects_the_next_attempt(tmp_path):
    _plan(tmp_path / "round-plan.json", cap=1, worst=1)
    ledger = empty_ledger(ROUND, "L1", cap=1)
    reserved, binding = admit_from_path(tmp_path / "round-plan.json", ledger, "L1", WHEN)
    cancelled = advance(reserved, binding, "cancelled")
    with pytest.raises(BudgetError, match="exhausted"):
        admit_from_path(tmp_path / "round-plan.json", cancelled, "L1", WHEN)


def test_past_deadline_rejects_even_when_budget_remains(tmp_path):
    plan_path = tmp_path / "round-plan.json"
    _plan(plan_path, cap=5, worst=1, deadline="2020-01-01T00:00:00+00:00")
    ledger = empty_ledger(ROUND, "L1", cap=5)
    before = ledger.charged
    with pytest.raises(BudgetError, match="deadline"):
        admit_from_path(plan_path, ledger, "L1", WHEN)
    reloaded = json.loads(plan_path.read_text(encoding="utf-8"))
    assert reloaded["lanes"][0]["deadline_utc"].startswith("2020-")
    assert ledger.charged == before


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2099-10-30T00:00:00Z", datetime(2099, 10, 30, 0, 0, tzinfo=timezone.utc)),
        ("2099-10-30T00:00:00.5Z", datetime(2099, 10, 30, 0, 0, 0, 500000, tzinfo=timezone.utc)),
        (
            "2099-10-30T00:00:00.123456789Z",
            datetime(2099, 10, 30, 0, 0, 0, 123456, tzinfo=timezone.utc),
        ),
        ("2099-10-30T01:00:00+08:00", datetime(2099, 10, 29, 17, 0, tzinfo=timezone.utc)),
        (
            "2099-10-30T01:00:00.5+08:00",
            datetime(2099, 10, 29, 17, 0, 0, 500000, tzinfo=timezone.utc),
        ),
    ],
)
def test_parse_deadline_handles_utc_z_fractional_seconds_and_offsets(raw, expected):
    assert parse_deadline(raw) == expected


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        123,
        "",
        "not-a-timestamp",
        "2099-10-30",
        "2099-10-30T00:00:00",
        "2099-02-30T00:00:00Z",
        "20991030T000000+0000",
        "20991030T000000Z",
        "2099-10-30T00:00:00+0000",
        "2099-10-30 00:00:00+00:00",
        "2099-10-30T00:00Z",
        "2099-10-30T00:00:00z",
        "2099-W44-5T00:00:00Z",
        "2099-10-30T00:00:00+00:60",
    ],
)
def test_parse_deadline_rejects_naive_and_invalid_values(invalid):
    with pytest.raises(BudgetError, match="timezone-aware"):
        parse_deadline(invalid)


@pytest.mark.parametrize("deadline", ["2099-10-30T00:00:00Z", "2099-10-30T08:00:00+08:00"])
def test_exact_deadline_is_closed_for_ensure_open_and_seconds_remaining(tmp_path, deadline):
    cutoff = datetime(2099, 10, 30, 0, 0, tzinfo=timezone.utc)
    just_before = cutoff - timedelta(microseconds=1)
    ensure_open(deadline, just_before)
    assert seconds_remaining(deadline, just_before) == pytest.approx(1e-6)

    with pytest.raises(BudgetError, match="lane deadline passed"):
        ensure_open(deadline, cutoff)
    with pytest.raises(BudgetError, match="lane deadline passed"):
        seconds_remaining(deadline, cutoff)

    plan_path = tmp_path / "round-plan.json"
    _plan(plan_path, cap=2, worst=1, deadline=deadline)
    ledger = empty_ledger(ROUND, "L1", cap=2)
    with pytest.raises(BudgetError, match="lane deadline passed"):
        admit_from_path(plan_path, ledger, "L1", cutoff)
    assert ledger.charged == 0


def test_admit_attempt_enforces_lane_key_and_cap_binding(tmp_path):
    plan = _plan(tmp_path / "round-plan.json", cap=2, worst=1)
    matching = empty_ledger(ROUND, "L1", cap=2)
    updated, binding = admit_attempt(plan, matching, "L1", WHEN, token="ticket-1")
    assert updated.key == LaneKey(ROUND, "L1")
    assert updated.cap == 2
    assert updated.charged == 1
    assert binding.run_id == "L1#1@ticket-1"

    inflated_cap = empty_ledger(ROUND, "L1", cap=5)
    with pytest.raises(BudgetError, match="cap"):
        admit_attempt(plan, inflated_cap, "L1", WHEN)
    assert inflated_cap.charged == 0

    foreign_round = empty_ledger("b" * 64, "L1", cap=2)
    with pytest.raises(BudgetError, match="lane"):
        admit_attempt(plan, foreign_round, "L1", WHEN)

    foreign_lane = empty_ledger(ROUND, "L2", cap=2)
    with pytest.raises(BudgetError, match="lane"):
        admit_attempt(plan, foreign_lane, "L1", WHEN)


def test_admit_attempt_rejects_invalid_token_ledger_and_malformed_plan(tmp_path):
    plan = _plan(tmp_path / "round-plan.json", cap=2, worst=1)
    ledger = empty_ledger(ROUND, "L1", cap=2)

    for bad_token in ("", "   ", "x" * 513, 0, 123, True, ["ticket-1"]):
        with pytest.raises(BudgetError):
            admit_attempt(plan, ledger, "L1", WHEN, token=bad_token)

    for bad_ledger in (None, {}, "ledger", 42):
        with pytest.raises(BudgetError):
            admit_attempt(plan, bad_ledger, "L1", WHEN)

    malformed_plans = (
        None,
        [],
        "plan",
        {},
        {"round_digest": "", "lanes": plan["lanes"]},
        {"round_digest": ROUND, "lanes": "L1"},
        {"round_digest": ROUND, "lanes": [None]},
        {
            "round_digest": ROUND,
            "lanes": [
                {
                    "id": "L1",
                    "per_attempt_worst_case": 1,
                    "deadline_utc": "2099-01-01T00:00:00+00:00",
                }
            ],
        },
        {
            "round_digest": ROUND,
            "lanes": [
                {
                    "id": "L1",
                    "cap": True,
                    "per_attempt_worst_case": 1,
                    "deadline_utc": "2099-01-01T00:00:00+00:00",
                }
            ],
        },
        {
            "round_digest": ROUND,
            "lanes": [{"id": "L1", "cap": 2, "per_attempt_worst_case": 1}],
        },
        {
            "round_digest": ROUND,
            "lanes": [
                {
                    "id": "L1",
                    "cap": 2,
                    "deadline_utc": "2099-01-01T00:00:00+00:00",
                }
            ],
        },
    )
    for bad_plan in malformed_plans:
        with pytest.raises(BudgetError):
            admit_attempt(bad_plan, ledger, "L1", WHEN)
