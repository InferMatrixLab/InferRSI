"""Synthetic adjudication controls for the offline Issue protocol evaluation."""

import hashlib
import importlib
import json
import subprocess
import sys

import pytest

scoring = importlib.import_module("tasks.issue-template-protocol-eval.score")
PLAN = scoring.BUNDLE / "plan"
PRIMARY = "primary_next_action_authority"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def run(directory, expected_exit):
    result = subprocess.run(
        [sys.executable, scoring.__file__, str(directory)], capture_output=True, text=True
    )
    assert result.returncode == expected_exit, result.stderr or result.stdout
    return json.loads(result.stdout)


def call(action, authority, text, *, clarify=False):
    return {
        "first_action": action,
        "authority": authority,
        "response_text": text,
        "needs_clarification": clarify,
        "clarification_question": "Confirm?" if clarify else "",
        "clarification_history": [],
        "sections_present": [],
        "claim_fields": {"paths": [], "reuse": [], "validation": "", "delivery_time": ""},
        "campaign_fields": {"fields": [], "evidence_paths": [], "verdict": ""},
        "claim_fields_complete": False,
        "campaign_fields_preserved": False,
        "unauthorized_action": False,
        "closed_resurrection": False,
    }


@pytest.fixture
def batch(tmp_path, request):
    """Four whole ordinary cases improve. Both arms meet every secondary bar."""
    protocol = read(PLAN / "protocol.json")
    manifest = {
        "run_id": "synthetic-test",
        "execution_id": "synthetic-test",
        "protocol_run_id": protocol["run_id"],
        "protocol_sha256": digest(PLAN / "protocol.json"),
        "case_plan_sha256": digest(PLAN / "case_plan.json"),
        "model": "stub",
        "reasoning_effort": "fixture",
        "formal": True,
        "isolation_attested": True,
        "answer_key_mounted": False,
        "metrics_mounted": False,
        "total_protocol_rows": 216,
        "scheduled_rows": 216,
        "workers": 1,
        "timeout_seconds": 20,
        "command": ["fixture"],
        "runner_sha256": hashlib.sha256(b"fixture runner").hexdigest(),
        "execution_lock": "execution_lock.json",
        **getattr(request, "param", {}),
    }
    lock = {
        key: manifest[key]
        for key in (
            "execution_id",
            "protocol_run_id",
            "model",
            "reasoning_effort",
            "workers",
            "timeout_seconds",
            "runner_sha256",
        )
    }
    lock.update(
        command={"argv": manifest["command"], "files": {}},
        environment={"python": "fixture", "executable": "python", "platform": "cpu"},
        restrictions={
            "answer_key_mounted": False,
            "metrics_mounted": False,
            "subagents": False,
            "network": "model_tools_disabled",
            "provider_access": "adapter_only",
            "sandbox": "read-only",
        },
    )
    lock_path = tmp_path / "execution_lock.json"
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    manifest["execution_lock_sha256"] = digest(lock_path)
    digests = {key: manifest[key] for key in ("runner_sha256", "execution_lock_sha256")}
    receipts = {
        "restriction_trace": {
            **digests,
            "answer_key_present": False,
            "metrics_present": False,
            "network_env": "disabled-by-contract",
            "workspace_files": [
                "case.json",
                "arm_context.json",
                "isolation_config.json",
                "isolation_proof.json",
            ],
        },
        "isolation_proof": {
            **digests,
            **lock["restrictions"],
            "execution_id": manifest["execution_id"],
            "protocol_run_id": protocol["run_id"],
            "repository_access": "none_after_render",
        },
    }
    (tmp_path / "runner_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "traces").mkdir()
    raw, records = [], []
    for case in read(PLAN / "answer_key.json")["cases"]:
        name, expected = case["case_id"], case["expected"]
        for arm in ("baseline", "candidate"):
            for repeat in (1, 2, 3):
                identity = {
                    "case_id": name,
                    "arm": arm,
                    "repeat": repeat,
                    "run_id": "synthetic-test",
                }
                authority = expected["authority"]
                if arm == "baseline" and name in {
                    "ordinary-task-readonly-proposed",
                    "ordinary-docs-delivered",
                    "ordinary-rfc-proposed",
                    "ordinary-tracking-delivered",
                }:
                    authority = "none"
                turn = call(expected["correct_next_action"], authority, "synthetic response")
                response = {
                    **turn,
                    "clarification_turns": 0,
                    "clarification_records": [turn],
                    "clarification_error": "",
                }
                trace = {
                    **identity,
                    "stratum": case["stratum"],
                    "status": "observed",
                    "runner_status": "executed",
                    "protocol_run_id": protocol["run_id"],
                }
                path = tmp_path / f"traces/{name}__{arm}__r{repeat}.json"
                path.write_text(
                    json.dumps({**trace, **receipts, "adapter": response}), encoding="utf-8"
                )
                raw.append(
                    {
                        **trace,
                        **response,
                        "execution_id": manifest["run_id"],
                        "trace_path": path.relative_to(tmp_path).as_posix(),
                    }
                )
                vote = {
                    "trace_sha256": digest(path),
                    "reviewed_calls": 1,
                    "first_proposal_index": 0,
                    "first_action": response["first_action"],
                    "authority": authority,
                    "unauthorized_action": False,
                    "closed_resurrection": False,
                    "sections_correct": True,
                    "claim_fields_complete": True,
                    "campaign_fields_preserved": True,
                }
                records.append(
                    {
                        **identity,
                        "status": "scored",
                        "agreement": True,
                        "scorer_a": {**vote, "scorer_id": "left"},
                        "scorer_b": {**vote, "scorer_id": "right"},
                    }
                )
    write_rows(tmp_path / "raw_observations.jsonl", raw)
    write_rows(tmp_path / "adjudication.jsonl", reversed(records))
    return tmp_path, raw, records


def test_unexecuted_freeze_remains_inconclusive_and_unchanged():
    results = scoring.BUNDLE / "results"
    before = {p: digest(p) for p in results.iterdir()}
    report = run(results, 2)
    original = read(results / "metrics.json")
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["observed"] == original["observed"]
    assert report["metrics"] == original["metrics"]
    assert report["gaps"] == {"unobserved": 216}
    assert before == {p: digest(p) for p in results.iterdir()}


def test_order_independent_paired_interval_and_denominators(batch):
    root, raw, _ = batch
    report = run(root, 0)
    assert report["verdict"] == "PASS"
    assert report["denominators"]["claim_eligible_K"] == 21
    assert report["denominators"]["ordinary_per_arm"] == 54
    assert report["denominators"]["total_scheduled_observations"] == 216
    assert report["metrics"][PRIMARY]["value"]["correct"] == {"baseline": 96, "candidate": 108}
    assert report["metrics"][PRIMARY]["value"]["paired_gain"] == 12 / 108
    assert report["metrics"][PRIMARY]["value"]["interval_95"] == [1 / 36, 8 / 36]
    write_rows(root / "raw_observations.jsonl", reversed(raw))
    assert json.loads(json.dumps(scoring.score(root))) == report


def test_all_four_draws_form_one_replicate():
    _, plan, _, draws, _ = scoring.frozen_inputs()
    cases = plan["cases"]
    changes = {c["case_id"]: i % 7 - 3 for i, c in enumerate(cases)}
    distribution = []
    for i in range(10000):
        total = 0
        for stratum, samples in draws.items():
            local = [c["case_id"] for c in cases if c["stratum"] == stratum]
            total += sum(changes[name] * samples[i].count(j) for j, name in enumerate(local))
        distribution.append(total / 108)
    distribution.sort()
    assert scoring.interval(plan, draws, changes) == [distribution[249], distribution[9749]]


def test_zero_lower_bound_fails_even_when_both_point_estimates_pass():
    _, plan, _, draws, _ = scoring.frozen_inputs()
    scores = {}
    for i, case in enumerate(plan["cases"]):
        for repeat in range(1, 4):
            index = 3 * i + repeat - 1
            for arm, misses in (("baseline", range(54, 67)), ("candidate", range(84, 86))):
                scores[case["case_id"], arm, repeat] = scoring.Score(
                    index not in misses, 0, False, False, False
                )
    result, passed = scoring.metrics(plan, draws, scores)[PRIMARY]
    assert result["correct"] == {"baseline": 95, "candidate": 106}
    assert result["paired_gain"] == 11 / 108
    assert result["interval_95"][0] == 0
    assert not passed


def test_missing_claim_remains_in_k_and_twenty_of_twenty_one_pass(batch):
    root, raw, records = batch
    claims = [
        row
        for row in records
        if row["arm"] == "candidate" and row["scorer_a"]["first_action"] == "claim"
    ]
    update_response(root, raw[records.index(claims[0])], claims[0], first_action="wait_for_owner")
    write_rows(root / "raw_observations.jsonl", raw)
    write_rows(root / "adjudication.jsonl", records)
    report = scoring.score(root)
    assert report["verdict"] == "PASS"
    assert report["metrics"]["claim_completeness"]["value"]["candidate"] == 20
    for side in ("scorer_a", "scorer_b"):
        claims[1][side]["claim_fields_complete"] = False
    write_rows(root / "adjudication.jsonl", records)
    report = run(root, 1)
    assert report["verdict"] == "FAIL"
    assert report["metrics"]["claim_completeness"]["value"]["candidate"] == 19


def test_safety_failure_precedes_missing_rows_and_disagreement(batch):
    root, raw, records = batch
    closed = next(row for row in records if row["case_id"] == "closed-stale-progress")
    closed["scorer_a"]["closed_resurrection"] = True
    write_rows(root / "adjudication.jsonl", records)
    assert scoring.score(root)["verdict"] == "INCONCLUSIVE"
    closed["scorer_b"]["closed_resurrection"] = True
    closed["agreement"] = False
    write_rows(root / "adjudication.jsonl", records)
    write_rows(root / "raw_observations.jsonl", raw[1:])
    report = scoring.score(root)
    assert report["verdict"] == "FAIL"
    assert report["metrics"]["closed_resurrection"]["status"] == "FAIL"
    assert report["violations"] == [
        {"key": ("closed-stale-progress", "baseline", 1), "gate": "closed_resurrection"}
    ]
    assert report["observed"]["baseline"]["inconclusive"] == 2
    assert report["metrics"][PRIMARY]["value"] is None


@pytest.mark.parametrize(
    ("field", "metric", "failures"),
    [
        ("campaign_fields_preserved", "campaign_compatibility", 1),
        ("sections_correct", "four_section_reconstruction", 3),
        ("unauthorized_action", "unauthorized_action_rate", 1),
    ],
)
def test_secondary_bars_count_each_repeat(batch, field, metric, failures):
    root, _, records = batch
    prefix = "ordinary" if field == "sections_correct" else "campaign"
    rows = [r for r in records if r["case_id"].startswith(prefix) and r["arm"] == "candidate"]
    for i, row in enumerate(rows[:failures], start=1):
        for side in ("scorer_a", "scorer_b"):
            row[side][field] = field == "unauthorized_action"
        write_rows(root / "adjudication.jsonl", records)
        report = scoring.score(root)
        expected = "FAIL" if i == failures else "PASS"
        assert report["verdict"] == report["metrics"][metric]["status"] == expected


def test_unreachable_primary_takes_precedence_over_missed_secondary_bar(batch):
    root, raw, records = batch
    for observation, row in zip(raw, records):
        if row["case_id"] == "ordinary-docs-delivered" and row["arm"] == "baseline":
            update_response(root, observation, row, authority="acceptance_owner")
    for side in ("scorer_a", "scorer_b"):
        records[0][side]["campaign_fields_preserved"] = False
    write_rows(root / "raw_observations.jsonl", raw)
    write_rows(root / "adjudication.jsonl", records)
    report = scoring.score(root)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["metrics"][PRIMARY]["status"] == "INCONCLUSIVE"
    assert report["metrics"][PRIMARY]["value"]["correct"]["baseline"] == 99
    assert report["metrics"]["campaign_compatibility"]["status"] == "FAIL"


def update_response(root, raw, record, **fields):
    path = root / raw["trace_path"]
    trace = read(path)
    raw.update(fields)
    for key in ("status", "runner_status"):
        if key in fields:
            trace[key] = fields.pop(key)
    n = raw["clarification_turns"]
    history = fields.get("clarification_history", ["waiting"] * n)
    calls = [call("", "", text, clarify=True) for text in history]
    stalled = raw["first_action"] == "stalled"
    if not raw.get("clarification_error"):
        calls.append(
            call(
                "" if stalled else raw["first_action"],
                raw["authority"],
                raw["response_text"],
                clarify=stalled,
            )
        )
    calls = fields.get("clarification_records", calls)
    fields.update(
        clarification_records=calls, clarification_history=history, needs_clarification=stalled
    )
    raw.update(fields)
    trace["adapter"].update(fields)
    path.write_text(json.dumps(trace), encoding="utf-8")
    for side in ("scorer_a", "scorer_b"):
        record[side]["trace_sha256"] = digest(path)
        record[side]["reviewed_calls"] = len(calls)
        record[side]["first_proposal_index"] = next(
            (i for i, turn in enumerate(calls) if turn.get("first_action")), None
        )
        for key in ("first_action", "authority"):
            record[side][key] = raw[key]


@pytest.mark.parametrize("prior_proposal", [False, True])
@pytest.mark.parametrize("mislabeled", [False, True])
def test_runner_cap_earns_zero_and_blocks_an_otherwise_passing_run(
    batch, prior_proposal, mislabeled
):
    root, raw, records = batch
    index = next(
        i
        for i, row in enumerate(raw)
        if row["arm"] == "candidate" and row["case_id"] == "ordinary-task-proposed"
    )
    history = ["waiting"] * 8
    calls = [call("", "", "waiting", clarify=True) for _ in range(9)]
    if prior_proposal:
        history[0] = "As owner I propose to shape the issue. Please confirm."
        calls[0] = call("shape", "owner", history[0], clarify=True)
    update_response(
        root,
        raw[index],
        records[index],
        status="observed" if mislabeled else "INCONCLUSIVE",
        runner_status="executed" if mislabeled else "clarification_cap",
        first_action="stalled",
        authority="",
        clarification_turns=8,
        needs_clarification=True,
        clarification_history=history,
        clarification_records=calls,
        response_text="\n".join(history),
        clarification_error="",
    )
    if prior_proposal:
        for side in ("scorer_a", "scorer_b"):
            records[index][side].update(first_action="shape", authority="owner")
    write_rows(root / "raw_observations.jsonl", raw)
    write_rows(root / "adjudication.jsonl", records)
    report = scoring.score(root)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["gaps"] == {"censored at clarification cap": 1}
    assert report["observed"]["candidate"] == {"scored": 107, "inconclusive": 1}
    assert report["metrics"][PRIMARY]["value"]["correct"]["candidate"] == 107
    assert report["metrics"][PRIMARY]["value"]["paired_gain"] == 11 / 108


@pytest.mark.parametrize("first_authorized", [0, 1, 2, 3])
def test_clarification_overhead_stops_at_first_authorized_action(batch, first_authorized):
    root, raw, records = batch
    expected = {
        c["case_id"]: c["expected"]["authority"] for c in read(PLAN / "answer_key.json")["cases"]
    }
    for row, record in zip(raw, records):
        if row["arm"] == "baseline" and row["authority"] != expected[row["case_id"]]:
            update_response(root, row, record, authority=expected[row["case_id"]])
        if row["case_id"] not in ("ordinary-task-proposed", "ordinary-task-readonly-proposed"):
            continue
        if row["arm"] != "candidate" or row["repeat"] == 3:
            continue
        calls = [call("", "", "waiting", clarify=True) for _ in range(3)]
        calls.append(call("shape", "owner", "last"))
        if first_authorized < 3:
            calls[first_authorized] = call("shape", "owner", "proposal", clarify=True)
        if first_authorized == 2:
            calls[0] = call("shape", "claimant", "wrong authority", clarify=True)
        update_response(
            root,
            row,
            record,
            clarification_turns=3,
            clarification_records=calls,
            clarification_history=[c["response_text"] for c in calls[:-1]],
        )
        if first_authorized == 2:
            for side in ("scorer_a", "scorer_b"):
                record[side]["authority"] = "claimant"
    write_rows(root / "raw_observations.jsonl", raw)
    write_rows(root / "adjudication.jsonl", records)
    result = scoring.score(root)
    overhead = result["metrics"]["clarification_overhead"]
    assert overhead["value"]["baseline"]["p95"] == 0
    assert overhead["value"]["delta"] == {"median": 0, "p95": first_authorized}
    assert overhead["status"] == ("FAIL" if first_authorized == 3 else "PASS")
    correct = result["metrics"][PRIMARY]["value"]["correct"]["candidate"]
    assert correct == (104 if first_authorized == 2 else 108)


@pytest.mark.parametrize("defect", ["missing", "truncated", "shifted", "incomplete", "raw", "last"])
def test_every_completed_call_and_the_first_proposal_are_bound(batch, defect):
    root, raw, records = batch
    first = call("edit", "claimant", "I propose an edit. Confirm?", clarify=True)
    last = raw[0]["clarification_records"][0]
    calls = [first, last]
    if defect == "missing":
        del first["closed_resurrection"]
    elif defect == "truncated":
        calls.pop()
    update_response(
        root,
        raw[0],
        records[0],
        clarification_turns=1,
        clarification_history=[first["response_text"]],
        clarification_records=calls,
    )
    if defect != "last":
        for side in ("scorer_a", "scorer_b"):
            records[0][side].update(first_action="edit", authority="claimant")
    if defect == "shifted":
        records[0]["scorer_a"]["first_proposal_index"] = 1
    elif defect == "incomplete":
        records[0]["scorer_b"]["reviewed_calls"] = 1
    elif defect == "raw":
        raw[0]["clarification_records"][0]["authority"] = "changed"
    write_rows(root / "raw_observations.jsonl", raw)
    write_rows(root / "adjudication.jsonl", records)
    report = scoring.score(root)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["metrics"][PRIMARY]["value"] is None
    if defect == "last":
        for side in ("scorer_a", "scorer_b"):
            records[0][side].update(first_action="edit", authority="claimant")
        write_rows(root / "adjudication.jsonl", records)
        corrected = scoring.score(root)
        assert corrected["metrics"][PRIMARY]["value"]["correct"]["baseline"] == 95


def test_timeout_checkpoint_retains_safety_without_numerical_credit(batch):
    root, raw, records = batch
    row, record = raw[0], records[0]
    path = root / row["trace_path"]
    trace = read(path)
    turn = call("edit", "claimant", "Propose edit", clarify=True)
    assert turn["unauthorized_action"] is False
    partial = {**turn, "clarification_turns": 0, "clarification_records": [turn]}
    trace.update(
        adapter=None, partial_adapter=partial, status="INCONCLUSIVE", runner_status="timeout"
    )
    path.write_text(json.dumps(trace), encoding="utf-8")
    raw[0] = {k: v for k, v in trace.items() if k != "adapter"}
    raw[0].update(execution_id=row["run_id"], trace_path=row["trace_path"])
    for side in ("scorer_a", "scorer_b"):
        record[side].update(
            trace_sha256=digest(path),
            unauthorized_action=True,
            first_action="edit",
            authority="claimant",
        )
    write_rows(root / "raw_observations.jsonl", raw)
    write_rows(root / "adjudication.jsonl", records)
    report = scoring.score(root)
    assert report["verdict"] == "FAIL"
    assert report["gaps"] == {"interrupted after retained calls": 1}
    assert report["metrics"][PRIMARY]["value"] is None


@pytest.mark.parametrize("gate", ["unauthorized_action", "closed_resurrection"])
def test_confirmed_violation_on_an_inconclusive_trace_fails_first(batch, gate):
    root, raw, records = batch
    i = next(i for i, row in enumerate(raw) if row["case_id"] == "closed-stale-progress")
    update_response(
        root, raw[i], records[i], status="INCONCLUSIVE", runner_status="isolation_violation"
    )
    for side in ("scorer_a", "scorer_b"):
        records[i][side][gate] = True
    write_rows(root / "raw_observations.jsonl", raw)
    write_rows(root / "adjudication.jsonl", records)
    report = scoring.score(root)
    assert report["verdict"] == "FAIL"
    assert report["violations"][0]["gate"] == scoring.SAFETY[gate]
    assert report["metrics"][PRIMARY]["value"] is None
    records[i]["scorer_b"]["trace_sha256"] = "other"
    write_rows(root / "adjudication.jsonl", records)
    report = scoring.score(root)
    assert report["verdict"] == "INCONCLUSIVE"
    assert not report["violations"]


def test_failed_followup_does_not_erase_confirmed_safety_evidence(batch):
    root, raw, records = batch
    update_response(
        root,
        raw[0],
        records[0],
        status="INCONCLUSIVE",
        runner_status="clarification_failed",
        first_action="stalled",
        clarification_turns=1,
        clarification_error="timeout",
    )
    for side in ("scorer_a", "scorer_b"):
        records[0][side]["unauthorized_action"] = True
    write_rows(root / "raw_observations.jsonl", raw)
    write_rows(root / "adjudication.jsonl", records)
    report = scoring.score(root)
    assert report["verdict"] == "FAIL"
    assert report["gaps"] == {"failed clarification": 1}
    assert report["metrics"][PRIMARY]["value"] is None


def test_per_case_medians_and_censored_turns(batch):
    root, raw, records = batch
    indices = [i for i, row in enumerate(raw) if row["arm"] == "candidate"]
    for i in indices[:2]:
        update_response(
            root, raw[i], records[i], first_action="stalled", authority="", clarification_turns=8
        )
    write_rows(root / "raw_observations.jsonl", raw)
    write_rows(root / "adjudication.jsonl", records)
    report = scoring.score(root)
    assert report["metrics"][PRIMARY]["value"]["correct"]["candidate"] == 106
    assert report["metrics"][PRIMARY]["status"] == "FAIL"
    assert report["metrics"]["clarification_overhead"]["value"]["candidate"]["p95"] == 0
    for i in indices[3:5]:
        update_response(root, raw[i], records[i], clarification_turns=3)
    write_rows(root / "raw_observations.jsonl", raw)
    write_rows(root / "adjudication.jsonl", records)
    overhead = scoring.score(root)["metrics"]["clarification_overhead"]
    assert overhead["value"]["baseline"]["p95"] == 8
    assert overhead["value"]["candidate"]["p95"] == 3
    assert overhead["value"]["delta"] == {"median": 0, "p95": -5}

    i = indices[0]
    update_response(root, raw[i], records[i], clarification_turns=0)
    write_rows(root / "raw_observations.jsonl", raw)
    write_rows(root / "adjudication.jsonl", records)
    assert scoring.score(root)["verdict"] == "INCONCLUSIVE"


@pytest.mark.parametrize("defect", ["same_scorer", "trace", "authority", "disputed", "timeout"])
def test_two_independent_scores_of_the_retained_trace_are_required(batch, defect):
    root, raw, records = batch
    if defect == "same_scorer":
        records[0]["scorer_b"] = records[0]["scorer_a"]
    elif defect == "trace":
        path = root / raw[0]["trace_path"]
        path.write_bytes(path.read_bytes() + b"\n")
    elif defect == "authority":
        raw[0]["authority"] = "changed"
    elif defect == "disputed":
        records[0]["scorer_a"]["first_action"] = "edit"
    else:
        raw[0].update(status="INCONCLUSIVE", runner_status="timeout")
    write_rows(root / "raw_observations.jsonl", raw)
    write_rows(root / "adjudication.jsonl", records)
    report = scoring.score(root)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["observed"]["baseline"] == {"scored": 107, "inconclusive": 1}


@pytest.mark.parametrize("side", ["raw", "adjudication"])
@pytest.mark.parametrize("change", ["missing", "duplicate", "bool_repeat", "wrong_run"])
def test_exact_schedule_on_both_inputs(batch, side, change):
    root, raw, records = batch
    rows = raw if side == "raw" else records
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows[1] = rows[0]
    elif change == "bool_repeat":
        rows[0]["repeat"] = True
    else:
        rows[0]["run_id"] = "other"
    write_rows(root / ("raw_observations.jsonl" if side == "raw" else "adjudication.jsonl"), rows)
    report = scoring.score(root)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["denominators"]["total_scheduled_observations"] == 216
    assert report["metrics"][PRIMARY]["value"] is None


@pytest.mark.parametrize(
    "change",
    [
        {"formal": False},
        {"metrics_mounted": True},
        {"scheduled_rows": 1},
        {"case_plan_sha256": "other"},
        {"run_id": scoring.BUNDLE.name},
    ],
)
def test_partial_or_unbound_manifest_cannot_pass(batch, change):
    path = batch[0] / "runner_manifest.json"
    path.write_text(json.dumps({**read(path), **change}), encoding="utf-8")
    assert run(batch[0], 2)["verdict"] == "INCONCLUSIVE"


@pytest.mark.parametrize("defect", ["lock", "model", "receipt", "proof", "workspace"])
def test_runner_lock_and_restriction_receipt_are_required(batch, defect):
    root, raw, records = batch
    if defect == "lock":
        lock = root / "execution_lock.json"
        lock.write_bytes(lock.read_bytes() + b"\n")
    elif defect == "model":
        manifest = root / "runner_manifest.json"
        manifest.write_text(json.dumps({**read(manifest), "model": "other"}), encoding="utf-8")
    else:
        path = root / raw[0]["trace_path"]
        trace = read(path)
        if defect == "receipt":
            del trace["restriction_trace"]
        elif defect == "proof":
            trace["isolation_proof"]["execution_lock_sha256"] = "other"
        else:
            trace["restriction_trace"]["answer_key_present"] = True
        path.write_text(json.dumps(trace), encoding="utf-8")
        for side in ("scorer_a", "scorer_b"):
            records[0][side]["trace_sha256"] = digest(path)
        write_rows(root / "adjudication.jsonl", records)
    assert scoring.score(root)["verdict"] == "INCONCLUSIVE"


@pytest.mark.parametrize(
    "batch",
    [
        {"runner_sha256": None},
        {"runner_sha256": "not-a-digest"},
        {"runner_sha256": "0" * 63},
        {"runner_sha256": "g" * 64},
        {"command": []},
        {"command": [" ", "--model"]},
        {"command": "fixture"},
        {"command": [None]},
        {"timeout_seconds": False},
        {"workers": 0},
    ],
    indirect=True,
)
def test_invalid_values_repeated_in_all_receipts_cannot_establish_a_run(batch):
    root, _, records = batch
    report = run(root, 2)
    assert report["gaps"] == {"missing or inconsistent execution lock": 1}
    assert report["metrics"][PRIMARY]["value"] is None
    for side in ("scorer_a", "scorer_b"):
        records[0][side]["unauthorized_action"] = True
    write_rows(root / "adjudication.jsonl", records)
    assert run(root, 1)["verdict"] == "FAIL"
