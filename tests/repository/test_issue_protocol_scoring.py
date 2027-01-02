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


@pytest.fixture
def batch(tmp_path):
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
                response = {
                    "first_action": expected["correct_next_action"],
                    "authority": authority,
                    "clarification_turns": 0,
                    "response_text": "synthetic response",
                }
                trace = {
                    **identity,
                    "stratum": case["stratum"],
                    "status": "observed",
                    "runner_status": "executed",
                    "protocol_run_id": protocol["run_id"],
                }
                path = tmp_path / f"traces/{name}__{arm}__r{repeat}.json"
                path.write_text(json.dumps({**trace, "adapter": response}), encoding="utf-8")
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
    # A different signed improvement in each case, in units of 1/108.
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
    # The same 11/108 net gain can be decisive or uncertain depending on matched cases.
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
    trace["adapter"].update(fields)
    path.write_text(json.dumps(trace), encoding="utf-8")
    for side in ("scorer_a", "scorer_b"):
        record[side]["trace_sha256"] = digest(path)
        for key in ("first_action", "authority"):
            record[side][key] = raw[key]


@pytest.mark.parametrize("prior_proposal", [False, True])
def test_runner_cap_earns_zero_and_blocks_an_otherwise_passing_run(batch, prior_proposal):
    root, raw, records = batch
    index = next(
        i
        for i, row in enumerate(raw)
        if row["arm"] == "candidate" and row["case_id"] == "ordinary-task-proposed"
    )
    history = ["waiting"] * 8
    if prior_proposal:
        history[0] = "As owner I propose to shape the issue. Please confirm."
    update_response(
        root,
        raw[index],
        records[index],
        status="INCONCLUSIVE",
        runner_status="clarification_cap",
        first_action="stalled",
        authority="",
        clarification_turns=8,
        needs_clarification=True,
        clarification_history=history,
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
    # Votes for another trace cannot confirm a violation on this one.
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
    # Two repeats at the cap in one case still leave the 35th case at zero.
    indices = [i for i, row in enumerate(raw) if row["arm"] == "candidate"]
    for i in indices[:2]:
        update_response(
            root, raw[i], records[i], first_action="stalled", authority="", clarification_turns=8
        )
    write_rows(root / "raw_observations.jsonl", raw)
    write_rows(root / "adjudication.jsonl", records)
    report = scoring.score(root)
    assert report["metrics"][PRIMARY]["value"]["correct"]["candidate"] == 106
    assert report["metrics"][PRIMARY]["status"] == "FAIL"  # only 10/108 improvement
    assert report["metrics"]["clarification_overhead"]["value"]["candidate"]["p95"] == 0
    for i in indices[3:5]:
        update_response(root, raw[i], records[i], clarification_turns=3)
    write_rows(root / "raw_observations.jsonl", raw)
    write_rows(root / "adjudication.jsonl", records)
    overhead = scoring.score(root)["metrics"]["clarification_overhead"]
    assert overhead["status"] == "FAIL"
    assert overhead["value"]["delta"] == {"median": 0, "p95": 3}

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
