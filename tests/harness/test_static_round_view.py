"""public_static_round_record matches the private static-round projection."""

import pytest

from inferrsi.harness.manager import _static_round
from inferrsi.harness.manager.static_round_view import public_static_round_record


@pytest.mark.parametrize(
    "record",
    [
        None,
        {},
        [],
        {"attempt_id": "plain"},
        {"attempt_id": "recovered", "box_recovery": {"status": "restored"}},
        {
            "attempt_id": "checked",
            "box_recovery": {"status": "restored"},
            "static_check": {
                "status": "clear",
                "feedback": "ok",
                "private_detail": "hidden",
            },
        },
        {
            "attempt_id": "l1",
            "pre_check": {
                "verdict": "PASS",
                "feedback": "ok",
                "handoff": {"secret": True},
            },
        },
    ],
)
def test_public_static_round_record_matches_private_projection(record):
    assert public_static_round_record(record) == _static_round.public(record)


def test_public_static_round_record_strips_box_recovery_and_keeps_check_fields():
    record = {
        "attempt_id": "checked",
        "box_recovery": {"status": "restored"},
        "static_check": {
            "status": "warning",
            "feedback": "note",
            "private_detail": "hidden",
        },
    }
    projected = public_static_round_record(record)
    assert "box_recovery" not in projected
    assert projected["static_check"] == {"status": "warning", "feedback": "note"}
    assert projected["pre_check"]["candidate_pre_check"] == "l0"
    assert projected["pre_check"]["status"] == "warning"
    assert projected["pre_check"]["feedback"] == "note"
