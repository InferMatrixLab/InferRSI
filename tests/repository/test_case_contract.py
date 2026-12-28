"""Validate individual Case Trace v1 projections from local producers and real fixtures."""

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from inferrsi.apps.views import case_trace as ct
from inferrsi.harness.records.optimization_log import read_latest_log
from tests.apps.test_optimization_session import session as session
from tests.apps.test_optimization_session import submit
from tests.apps.test_optimization_session import task as task
from tests.fixtures.search_path_demo import build_demo
from tests.fixtures.task_profile_demo import simulated_profile
from tools.evidence import trace_view
from tools.evidence.search_path import from_log

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((ROOT / "trace/case_trace.schema.json").read_bytes())
VALIDATOR = Draft202012Validator(SCHEMA)


def test_schema_tracks_the_constructor_and_excludes_the_review_envelope():
    Draft202012Validator.check_schema(SCHEMA)
    assert SCHEMA["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert set(SCHEMA["properties"]["source"]["enum"]) == set(ct.SOURCES)
    assert set(SCHEMA["$defs"]["attempt"]["required"]) == set(ct.attempt("row"))
    for source in ct.SOURCES:
        case = ct.make_case("example", "Example", source)
        VALIDATOR.validate(case)
        assert set(SCHEMA["required"]) == set(case)
        assert not VALIDATOR.is_valid(ct.review([case]))


def test_checkout_cases_with_reconstructed_simulated_and_exploratory_records(tmp_path):
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps(simulated_profile()), encoding="utf-8")
    demo = build_demo(tmp_path / "demo")
    review = trace_view.build(
        ROOT, record="20261203T135346Z-bb5499bd8788", trials="qwen-vats-gvo-910b1-20261124",
        profiles=[profile], searches=[demo],
    )
    assert {"qwen-a2", "campaign-trace", "vats", "inkling", "profile", "simulated"} <= {
        c["source"] for c in review["cases"]
    }
    for case in review["cases"]:
        VALIDATOR.validate(case)
        counts = case["coverage"]
        assert counts["attempts"] == len(case["attempts"])
        assert counts["controls"] == len(case["controls"])
        assert counts["measured_attempts"] == sum(bool(a["metrics"]) for a in case["attempts"])


def test_native_entries_and_manual_log_projections(tmp_path):
    native = ct.native_review(tmp_path, {
        "campaign_id": "fixture", "synthetic": True,
        "candidates": [{"candidate_id": "A", "round": 1, "state": "recorded",
                        "quality": "not_recorded", "candidate_median": 2}],
    })
    case, = native["cases"]
    assert case["source"] == "native"
    VALIDATOR.validate(case)
    log, _, _ = read_latest_log(build_demo(tmp_path / "demo"))
    for source in ("campaign", "reconstructed"):
        path = from_log(log, source=source)
        assert path["source"] == source
        VALIDATOR.validate(ct.from_search(path))
    log["search_space"].update(state="redacted", missing_reason="Withheld")
    redacted = ct.from_search(from_log(log))
    assert redacted["coverage"]["search"] == "redacted"
    VALIDATOR.validate(redacted)


def test_duplicate_case_id_rejected_even_when_sources_differ():
    a = ct.make_case("repeat", "A", "example")
    b = ct.make_case("repeat", "B", "protocol")
    with pytest.raises(ValueError, match="distinct case IDs"):
        ct.review([a, b])


def test_managed_session_and_nested_views_are_review_only(session, capsys, monkeypatch):
    monkeypatch.setenv("INFERRSI_AUTO_TRACE", "1")
    submit(session, 2, capsys)
    case, = json.loads((session / "trace/trace.json").read_bytes())["cases"]
    VALIDATOR.validate(case)
    assert case["source"] == "managed" and case["coverage"]["search"] == "partial"
    assert case["feedback"]["attempts"] == 1 and case["profile"]["source"] == "measured"
    for key in ("profile", "feedback", "search_path"):
        for override in ({"eligible_for_evolver": True}, {"allowed_use": "training"},
                         {"raw_input": "not a projection"}):
            assert not VALIDATOR.is_valid({**case, key: {**case[key], **override}})
        assert not VALIDATOR.is_valid({**case, key: ct.LIMITS})


def test_required_fields_and_extensions_are_the_same_for_attempts_and_controls():
    measurement = ct.metric(None, 0, None, scenario="local")
    row = ct.attempt("trial", metrics=[measurement], strategy="fixture")
    baseline = ct.attempt("control", metrics=[measurement])
    case = ct.make_case("demo", "Demo", "native", attempts=[row], controls=[baseline], local=True)
    VALIDATOR.validate(case)
    assert set(SCHEMA["$defs"]["metric"]["required"]) == set(measurement)
    for obj in (case, case["coverage"], row, baseline, measurement):
        obj["unexpected"] = True
        assert not VALIDATOR.is_valid(case)
        del obj["unexpected"]
        for key in list(obj):
            value = obj.pop(key)
            assert not VALIDATOR.is_valid(case), key
            obj[key] = value
    for obj, key, bad in (
        (case, "source", "unknown"), (case, "allowed_use", "training"),
        (case, "eligible_for_evolver", True), (case["coverage"], "controls", -1),
        (baseline, "attempt_id", ""), (row, "round", True), (row, "option_ids", "a"),
        (row, "extensions", []), (measurement, "value", False), (measurement, "value", None),
    ):
        original, obj[key] = obj[key], bad
        assert not VALIDATOR.is_valid(case), key
        obj[key] = original
    VALIDATOR.validate(case)


def test_producer_checks_cross_row_identity_and_finite_numbers():
    first = ct.attempt("trial", candidate_id="same")
    retry = ct.attempt("retry", candidate_id="same")
    VALIDATOR.validate(ct.make_case("demo", "Demo", "native", attempts=[first, retry]))
    collision = ct.attempt("trial", candidate_id="different")
    with pytest.raises(ValueError, match="Ambiguous attempt identity"):
        ct.make_case("demo", "Demo", "native", attempts=[first], controls=[collision])
    for bad in (float("nan"), float("inf"), False):
        with pytest.raises(ValueError):
            ct.metric("decode", bad, "tok/s")
