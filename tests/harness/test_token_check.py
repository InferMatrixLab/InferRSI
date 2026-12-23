"""Neither the device clock nor a candidate speed difference is a correctness oracle."""

import time
from types import SimpleNamespace

import pytest

from inferrsi.harness.evaluator import _device_probes as probes
from inferrsi.harness.evaluator import _screening, _token_check
from inferrsi.harness.evaluator._l1_gate import DEFAULT_PROBE_THRESHOLDS
from inferrsi.harness.evaluator._tensor_entry import CoverageGap

PROFILE = {"centers": [39], "relative_limit": 0.25, "noise_us": 2, "max_windows": 18}


def corpus():
    def rows(start, stop):
        return [dict(shape=[1, n, 64], stride=[n * 64, 64, 1], dtype="bfloat16",
                     quantization="none", tp_local_width=64, baseline_time_share=0.05)
                for n in range(start, stop)]
    return dict(schema_version=1, real=rows(20, 40), non_aligned=rows(40, 66),
                holdout=rows(66, 76))


PLAN = {"stage": "S2", "required_probes": ["L1_A"], "base_probes": ["L1_A"],
        "token_check": PROFILE,
        "token_domain": _token_check.domain({"config": {"hidden_size": 64}}, corpus())}


def groups(profile=PROFILE, *, data=None, plan=PLAN):
    return _token_check.controls({"token_check": profile}, data or corpus(), plan)[1]


def run(profile, timings, *, plan=PLAN):
    calls = []
    evidence = {"status": "completed", "device_executed": True, "executed_probes": ["L1_A"],
                "probe_results": {"L1_A": {"status": "passed"}}}

    def prepare(row, changed):
        n = row["shape"][1]

        def measure():
            calls.append((n, changed))
            return timings[n]

        return measure

    selected = groups(profile, plan=plan)
    rows = {id(r): r for group in selected for r in group}
    evidence["workloads"] = {"L1_A": {"cases": list(rows.values())}}
    _token_check.compare(selected, profile, prepare, time.time() + 10, evidence)
    return calls, evidence


@pytest.mark.parametrize("scale", [1, 1000])
@pytest.mark.parametrize("condition", ["complete", "missing", "wrong"])
def test_s2_is_independent_of_absolute_speed_and_legacy_timing(scale, condition):
    _, proof = run(PROFILE, {38: 10 * scale, 39: 10 * scale, 40: 10 * scale})
    if condition == "missing":
        del proof["token_checks"]
    elif condition == "wrong":
        proof["precision_ok"] = False
    result = _screening.evaluate(PLAN, proof, candidate_files=set())
    expected = {"complete": "PASS", "missing": "INCONCLUSIVE", "wrong": "FAIL"}
    assert result["verdict"] == expected[condition]
    assert result["allow_downstream"] == (condition != "wrong")
    for legacy in ({"speedup_pct": 90}, {"max_single_shape_degradation_pct": 1000},
                   {"noise_exceeded": True}):
        timed = _screening.evaluate(PLAN, {**proof, "timing": legacy}, candidate_files=set())
        assert timed == result


def test_historical_fused_39_is_reviewed_once_and_never_rejected_for_speed():
    calls, evidence = run(PROFILE, {38: 16.18, 39: 11.42, 40: 16.06})
    cycle = [38, 39, 40, 39, 40, 38, 40, 38, 39]
    assert calls == [(n, changed) for changed in (False, True) for n in cycle]
    assert evidence["token_windows"] == 18
    check, = evidence["token_checks"]
    assert check["changed"] == check["first"]
    assert check["first"]["center_gain"] == pytest.approx(0.4063, abs=0.0001)
    assert _screening.evaluate(PLAN, evidence, candidate_files=set())["verdict"] == "PASS"


@pytest.mark.parametrize("profile,times", [
    (PROFILE, [2, 1, 2]), (PROFILE, [105, 100, 105]),
    ({"centers": [39], "max_windows": 9}, [16, 8, 16]),
])
def test_noise_or_missing_calibration_only_records(profile, times):
    calls, evidence = run(profile, dict(zip([38, 39, 40], times)))
    assert len(calls) == 9 and not evidence["token_checks"][0]["first"]["review"]


def test_interval_and_lookup_reuse_the_same_real_rows():
    plan = {**PLAN, "lookup_integers": [39, 40, 40]}
    calls, evidence = run({**PROFILE, "max_windows": 12}, dict.fromkeys(range(38, 42), 10),
                          plan=plan)
    assert [item["tokens"] for item in evidence["token_checks"]] == [[38, 39, 40], [39, 40, 41]]
    assert len(calls) == 12 and {n for n, _ in calls} == {38, 39, 40, 41}
    for check in evidence["token_checks"]:
        tokens = check["tokens"]
        sequence = [n for n, _ in calls if n in tokens]
        for position in range(3):
            assert sorted(sequence[position::3]) == tokens


@pytest.mark.parametrize("field,value", [
    ("shape", [1, 41, 64]), ("stride", [6400, 1, 40]), ("dtype", "float32"),
])
def test_actual_neighbors_required(field, value):
    data = corpus()
    data["non_aligned"][0][field] = value
    with pytest.raises(CoverageGap):
        groups(data=data)


def test_budget_timer_and_deadline_gaps():
    with pytest.raises(CoverageGap, match="review_budget"):
        run({**PROFILE, "max_windows": 9}, {38: 40, 39: 10, 40: 10})
    with pytest.raises(CoverageGap, match="timer"):
        run(PROFILE, {38: 1, 39: 0, 40: 1})
    with pytest.raises(TimeoutError):
        _token_check.compare(groups(), PROFILE, lambda *_: pytest.fail("late launch"), 1, {})


@pytest.mark.parametrize("flag,value", [
    ("precision_ok", False), ("readonly_mutated", True), ("cache_aliasing_ok", False),
    ("multistream_ok", False), ("env_invariance_ok", False), ("graph_replay_ok", False),
    ("resource_leak_ok", False),
])
def test_hard_errors_still_win_over_coverage(flag, value):
    evidence = {"status": "inconclusive", "coverage_gaps": ["untriggered"], flag: value}
    result = _screening.evaluate(PLAN, evidence, candidate_files=set())
    assert result["verdict"] == "FAIL" and not result["allow_downstream"]


def test_missing_coverage_is_distinct_from_unknown_isolation():
    _, evidence = run(PROFILE, {38: 10, 39: 10, 40: 10})
    evidence.pop("token_checks")
    for unsafe in (False, True):
        evidence["isolation_unverified"] = unsafe
        result = _screening.evaluate(PLAN, evidence, candidate_files=set())
        assert result["verdict"] == "INCONCLUSIVE" and result["allow_downstream"] != unsafe


@pytest.mark.parametrize("fault", ["ok", "wrong", "mutated"])
def test_timed_path_waits_for_consumer_and_checks_the_actual_output(monkeypatch, fault):
    calls = []

    class Tensor:
        dtype = "float"

        def clone(self):
            return Tensor()

    class Event:
        def record(self):
            calls.append("event")

        def synchronize(self):
            calls.append("wait")

        def elapsed_time(self, stop):
            assert calls == ["event", "candidate", "join", "event", "wait"]
            return 0.016

    def candidate(x):
        calls.append("candidate")
        return Tensor(), "join"

    api = SimpleNamespace(Event=lambda enable_timing: Event(),
                          current_stream=lambda: SimpleNamespace(wait_event=calls.append))
    torch = SimpleNamespace(equal=lambda *_: fault != "mutated")
    monkeypatch.setattr(probes, "_close", lambda *_: fault != "wrong")
    window = _token_check.window(torch, api, (candidate, Tensor(), lambda x: x, {}), False)
    if fault == "ok":
        assert window() == 16
    else:
        with pytest.raises(probes.GateFailure):
            window()


def test_device_driver_reuses_correctness_rows_without_pair_timing(monkeypatch, tmp_path):
    import json

    from inferrsi.harness.evaluator import _s2_device as s2
    from inferrsi.harness.evaluator._qwen2_replay import select_shapes

    source = tmp_path / "shapes.json"
    source.write_text(json.dumps(corpus()))
    adapter = {"config": {"hidden_size": 64}, "token_check": PROFILE, "graph_required": False,
               "tolerances": {"L1_A": {"bfloat16": {}}}}
    manifest = {"backend": "cuda", "thresholds": DEFAULT_PROBE_THRESHOLDS,
                "assets": {"op_shape_corpus": source}}
    api = SimpleNamespace(synchronize=lambda: None)
    entry = SimpleNamespace(bind=lambda torch, api, op: op)
    evidence = {"workloads": {}, "load_seconds": 0.0}
    counts = []

    def cases(torch, qwen2, archive, adapter, ordered, sampling, limits, backend, details):
        for row in select_shapes(ordered, [], 64, limits, False)["shapes"]:
            yield row, row["shape"][1], ("baseline", "candidate"), None

    def numeric(torch, api, runs, x, ref, tolerance, proof):
        assert runs == ["baseline", "candidate"]
        proof["device_executed"] = True
        counts.append(x)

    def window(torch, api, case, changed):
        assert case[0] == "candidate" and case[1] in counts and not changed
        return lambda: 11

    monkeypatch.setattr(s2, "op_cases", cases)
    monkeypatch.setattr(_token_check, "window", window)
    monkeypatch.setattr(probes, "_numeric", numeric)
    monkeypatch.setattr(probes, "_stream_check", lambda *_: None)
    monkeypatch.setattr(probes, "_trace", lambda *_: pytest.fail("unexpected trace"))
    monkeypatch.setattr(probes, "_measure_abba", lambda *_: pytest.fail("legacy timing"))
    s2._exercise(None, api, None, None, manifest, adapter, {**PLAN, "finding_probe_map": []},
                 {"L1_A": [entry, entry]}, {"L1_A": "op.py"}, time.time() + 10, evidence)
    assert len(counts) == len(set(counts)) == 40
    assert evidence["token_windows"] == 9
    assert _screening.evaluate(PLAN, evidence, candidate_files={"op.py"})["verdict"] == "PASS"


def test_missing_review_never_authorizes_success():
    _, evidence = run(PROFILE, {38: 16.18, 39: 11.42, 40: 16.06})
    evidence["token_checks"][0].pop("changed")
    result = _screening.evaluate(PLAN, evidence, candidate_files=set())
    assert result["verdict"] == "INCONCLUSIVE" and result["allow_downstream"]


def test_already_expired_probe_cannot_discard_unknown_isolation():
    from inferrsi.harness.evaluator import _l1_timing as timing

    result = timing.decide(
        PLAN, {"finished_at": 11, "status": "timeout", "evidence": {"isolation_unverified": True}},
        deadline=10, outer=20, manager_at=12, observed_at=None, cancellation=None,
        candidate_files=set(),
    )
    assert result["verdict"] == "INCONCLUSIVE" and not result["allow_downstream"]


@pytest.mark.parametrize("fault", ["wrong_center", "wrong_layout", "wrong_domain", "missing_review",
                                   "wrong_count", "missing_profile", "negative_trace"])
def test_unverified_controls_continue_without_qualifying(fault):
    _, evidence = run(PROFILE, {38: 100, 39: 10, 40: 100})
    check, = evidence["token_checks"]
    plan = dict(PLAN)
    if fault == "wrong_center":
        plan["token_check"] = {**PROFILE, "centers": [30]}
    elif fault == "wrong_layout":
        evidence["workloads"]["L1_A"]["cases"][0]["dtype"] = "float32"
    elif fault == "wrong_domain":
        for row in evidence["workloads"]["L1_A"]["cases"]:
            row["dtype"] = "float32"
    elif fault == "missing_review":
        check["first"]["review"] = False
        del check["changed"]
        evidence["token_windows"] = 9
    elif fault == "wrong_count":
        evidence["token_windows"] = 9
    elif fault == "missing_profile":
        del plan["token_check"]
    else:
        evidence["trace_attribution_ok"] = False
    decision = _screening.evaluate(plan, evidence, candidate_files=set())
    assert decision["verdict"] == "INCONCLUSIVE" and decision["allow_downstream"]


@pytest.mark.parametrize("profile", [None, {**PROFILE, "max_windows": 9}, PROFILE])
def test_operator_gap_cannot_hide_a_bad_layer(profile, tmp_path, monkeypatch):
    import json

    from inferrsi.harness.evaluator import _s2_device as s2
    from inferrsi.harness.evaluator._qwen2_replay import select_shapes

    data = tmp_path / "rows.json"
    data.write_text(json.dumps(corpus()))
    limits = DEFAULT_PROBE_THRESHOLDS
    probes_to_run = ["L1_A", "L1_B"]
    plan = dict(PLAN, base_probes=probes_to_run, required_probes=probes_to_run,
                finding_probe_map=[])
    adapter = {"config": {"hidden_size": 64}, "token_check": profile, "graph_required": False,
               "tolerances": {w: {"bfloat16": {}} for w in probes_to_run}}
    manifest = {"backend": "cuda", "thresholds": limits, "assets": {"op_shape_corpus": data}}
    proof = {"status": "inconclusive", "workloads": {}, "load_seconds": 0.0}
    counts = []

    def op_cases(*args):
        for row in select_shapes(args[4], [], 64, limits, False)["shapes"]:
            yield row, row["shape"][1], (1, 2), None

    def numeric(torch, api, runs, x, ref, tolerance, evidence):
        counts.append(x)
        if profile is PROFILE and x == 39:
            raise CoverageGap("baseline_outside_calibrated_tolerance")
        if x == "layer":
            raise probes.GateFailure("precision_ok")

    monkeypatch.setattr(s2, "op_cases", op_cases)
    monkeypatch.setattr(s2, "layer_cases", lambda *_: iter([
        ({"dtype": "bfloat16"}, "layer", (1, 2), None),
    ]))
    monkeypatch.setattr(probes, "_numeric", numeric)
    monkeypatch.setattr(probes, "_stream_check", lambda *_: None)
    monkeypatch.setattr(_token_check, "window",
                        lambda t, a, case, c: lambda: 10 if case[1] == 39 else 100)
    api = SimpleNamespace(synchronize=lambda: None)
    entry = SimpleNamespace(bind=lambda t, a, op: op)
    with pytest.raises(probes.GateFailure, match="precision_ok"):
        s2._exercise(None, api, None, SimpleNamespace(keys=None, get_tensor=lambda k: None),
                     manifest, adapter, plan, {w: [entry, entry] for w in probes_to_run},
                     {}, time.time() + 5, proof)
    assert len(counts) == 41 and counts[-1] == "layer"
    if profile is PROFILE:
        assert proof["coverage_gaps"] == [
            "baseline_outside_calibrated_tolerance", "missing_token_controls",
        ]
    else:
        assert proof["coverage_gaps"] == [
            "insufficient_token_review_budget" if profile else "missing_token_check",
        ]


def test_s2_audits_all_coverage_gaps_without_mutating_probe_evidence():
    from inferrsi.harness.evaluator import _l1_timing

    proof = {"coverage_gaps": ["missing_layer", "missing_layer"], "trace_attribution_ok": False}
    decision = _screening.evaluate(PLAN, proof, candidate_files=set())
    assert _l1_timing.audit_fields({}, decision, None)["coverage_gaps"] == [
        "missing_layer", "unverified_execution_path", "missing_token_controls",
    ]
    assert proof["coverage_gaps"] == ["missing_layer", "missing_layer"]
    assert decision["verdict"] == "INCONCLUSIVE" and decision["allow_downstream"]


@pytest.mark.parametrize("reason", [
    "single_file_entry_mismatch", "missing_or_unsupported_tensor_entry",
])
def test_device_entry_gap_preserves_reason_after_host_preparation(tmp_path, reason):
    import json

    from inferrsi.harness.evaluator import _s2_device

    asset = tmp_path / "adapter.json"
    asset.write_text(json.dumps({"schema_version": 1, "model": "qwen2", "graph_required": False,
                                 "entries": {"L1_A": "op.py"}}))
    manifest = {"assets": {"adapter": asset, "op_shape_corpus": "present"}, "backend": "cuda",
                "thresholds": {}, "probes": ["L1_A"]}
    entry = "different.py" if reason == "single_file_entry_mismatch" else None
    proof = _s2_device.run(manifest, PLAN, tmp_path, tmp_path, time.time() + 5,
                           snapshot_ids=(None, None), single_file_entry=entry)
    assert proof["status"] == "inconclusive" and proof["coverage_gaps"] == [reason]
    assert proof["isolation_unverified"] and not proof["device_executed"]


def test_flagged_shape_needs_attribution_on_every_reserved_row():
    _, proof = run(PROFILE, {38: 10, 39: 10, 40: 10})
    plan = dict(PLAN, required_probes=["L1_A", "shape_domain_sweep"])
    proof["trace_attribution_ok"] = True
    proof["executed_probes"].append("shape_domain_sweep")
    proof["probe_results"]["shape_domain_sweep"] = {"status": "passed"}
    rows = proof["workloads"]["L1_A"]["cases"]
    for row in rows:
        row["trace_path"] = "baseline"
    assert _screening.evaluate(plan, proof, candidate_files=set())["verdict"] == "PASS"
    del rows[-1]["trace_path"]
    decision = _screening.evaluate(plan, proof, candidate_files=set())
    assert decision["verdict"] == "INCONCLUSIVE" and decision["allow_downstream"]
