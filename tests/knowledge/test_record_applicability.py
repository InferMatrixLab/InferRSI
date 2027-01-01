"""Authoring and delivery controls for Record applicability. No network or device."""

import json
from copy import deepcopy
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path

import pytest

from inferrsi.knowledge.atomic.decision_view import DecisionReader, RecordPin
from inferrsi.knowledge.atomic.record_contract import index_records, validate_transition

LIB = Path(__file__).resolve().parents[2] / "src/inferrsi/knowledge/data/skill_library"
CANDIDATE = Path(__file__).resolve().parents[2] / "knowledge-candidates"
READY = "ready.cuda.llm.recurrent_state_drafting"
ENGINE = "run-only-on-the-verified-engine"


@pytest.fixture
def record():
    return json.loads((CANDIDATE / "records" / (READY + ".json")).read_bytes())


def action(row):
    return next(r for r in row["recommendations"] if r["id"] == ENGINE)


def test_when_alone_needs_new_review(record):
    before = index_records([deepcopy(record)])
    action(record)["when"]["hardware"] = "NVIDIA-B200"
    with pytest.raises(ValueError, match="recheck"):
        validate_transition(before, index_records([record]))


@pytest.mark.parametrize("field", ["anchor", "acceptance", "requires", "evidence_refs"])
def test_reject_incomplete_action(record, field):
    item = action(record)
    item[field] = [] if field in ("requires", "evidence_refs") else ""
    with pytest.raises(ValueError, match=field):
        index_records([record])


def test_skill_links_are_not_item_coverage(record):
    from inferrsi.knowledge.atomic.searchspace_index import resolve_record_cells

    card = json.loads((CANDIDATE / "tasks/inference-task-router/references/routes/performance.json")
                      .read_bytes())
    index = index_records([record])
    cells = resolve_record_cells("task-performance", card, index)
    assert ("package:" + READY, ENGINE) in cells[("Accelerator", "Verify")]
    assert not resolve_record_cells("task-performance", {"task": "performance",
                                    "candidate_skill_ids": [READY]}, index)
    assert not resolve_record_cells("task-performance", card, {})
    with pytest.raises(ValueError, match="task"):
        resolve_record_cells("task-debug", card, index)


def test_measurement_needs_bound_trial(record):
    claim = record["claims"][1]
    claim["use"] = "effect"
    claim["review"].update(evidence="measurement", recheck_by="2030-01-01T00:00:00Z")
    claim["when"]["workload"] = "example"
    with pytest.raises(ValueError, match="trial"):
        index_records([record])


def test_source_recheck_and_exemption_are_independent(record):
    misplaced = deepcopy(record)
    action(misplaced)["review"]["rechecked_at"] = "bad-time"
    with pytest.raises(ValueError, match="rechecked_at"):
        index_records([misplaced])
    amended = deepcopy(record)
    amended["sources"][0].pop("rechecked_at", None)
    with pytest.raises(ValueError, match="rechecked_at"):
        index_records([amended])
    action(record)["unrestricted"] = {"engine": " "}
    with pytest.raises(ValueError, match="unrestricted"):
        index_records([record])


def test_explicit_exception_needs_its_own_evidence(record):
    item = action(record)
    item.update(requires=[], requires_exception="The launcher checks are directly cited.")
    assert index_records([record])[("package:" + READY, ENGINE)].requires == ()
    item["evidence_refs"] = []
    with pytest.raises(ValueError, match="evidence_refs"):
        index_records([record])


def test_cannot_turn_bounded_engine_into_analogy_or_any(record):
    action(record)["analogue_on"] = ["engine"]
    with pytest.raises(ValueError, match="analogue_on"):
        index_records([record])
    del action(record)["analogue_on"]
    action(record)["when"]["engine"] = "any"
    with pytest.raises(ValueError, match="when.engine"):
        index_records([record])
    del action(record)["when"]["engine"]
    with pytest.raises(ValueError, match="engine"):
        index_records([record])


def test_recheck_needs_a_decision_and_new_reason(record):
    index = index_records([deepcopy(record)])
    record["when"] = {"phase": "decode"}
    review = record["scope_review"]
    at = datetime.fromisoformat(review["rechecked_at"].replace("Z", "+00:00"))
    review["rechecked_at"] = (at + timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with pytest.raises(ValueError, match="fresh recheck"):
        validate_transition(index, index_records([record]))
    review["reason"] = "Checked the decode phase against the launcher and adapter."
    validate_transition(index, index_records([record]))
    review["decision"] = "pending"
    with pytest.raises(ValueError, match="confirmed"):
        index_records([record])


def reader(record, *, actions=True):
    raw = json.dumps(record).encode()
    ref = "package:" + record["id"]
    pin = RecordPin.from_reviewed(ref, "fixture", sha256(raw).hexdigest(), record)
    return DecisionReader("fixture", (pin,), lambda generation, opened: raw,
                          allow_actions=lambda opened: actions)


def test_route_observes_grants(record):
    card = {"task": "performance", "record_cells": [["Accelerator", "Verify"]]}
    cell = ("Accelerator", "Verify")
    results = reader(record, actions=False).route_items("task-performance", card)
    assert {key[1] for key in results[cell]} == {claim["id"] for claim in record["claims"]}
    card["record_cells"] = [["Accelerator", "Profile"]]
    assert reader(record).route_items("task-performance", card) == {}


def test_w8a8_prerequisite_cannot_support_bf16_action(record):
    # Synthetic #509 conflict. Only the supporting claim carries the dtype constraint.
    item = action(record)
    del item["when"]["dtype"]
    claim = next(c for c in record["claims"] if c["id"] == item["requires"][0]["id"])
    claim["when"]["dtype"] = "W8A8"
    target = {"backend": "cuda", "model": "Qwen3.8-27B", "engine": "SGLang"}
    control = reader(record)
    for dtype in ("W8A8", "BF16"):
        now = datetime.fromisoformat(record["scope_review"]["rechecked_at"].replace("Z", "+00:00"))
        view = control.read("package:" + READY, target=dict(target, dtype=dtype),
                            purpose="action", as_of=now)
        body = json.loads(view.body)
        assert (ENGINE in {row["id"] for row in view.receipt["delivered"]}) == (dtype == "W8A8")
        if dtype == "BF16":
            notice = next(w for w in body["warnings"] if w["id"] == ENGINE)
            assert notice["verdict"] == "conflict" and notice["reasons"] == ["conflict.dtype"]
            assert item["text"].encode() not in view.body
