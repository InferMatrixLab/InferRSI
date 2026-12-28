"""Offline Omni summaries must not invent provenance, coverage or timing boundaries."""

import hashlib
import json

import pytest

from inferrsi.benchmark.omni_http.offline import interpret_omni_report

CLIENT = {"script": "diffusion_benchmark_serving.py", "revision": "30fd6e65"}
SERVER = {"pipeline": "Wan22I2VPipeline", "method": "diffuse", "revision": "30fd6e65"}
K = "Wan22I2VPipeline.diffuse"
STAGE = f"/stage_durations_mean/{K}"


def project(data, **sources):
    report = interpret_omni_report(data, **sources)
    return {row["source"]["pointer"]: row for row in report.to_dict()["observations"]}


def test_same_summary_does_not_distinguish_shared_independent_or_missing_timings():
    # Two successful requests. A timer can be shared across both, or absent on one.
    def summary(events, assignments):
        values = [events[key] for key in assignments if key is not None]
        return json.dumps({
            "completed_requests": len(assignments),
            "failed_requests": 0,
            "latency_mean": 10,
            "stage_durations_mean": {K: sum(values) / len(values)},
            "stage_durations_p50": {K: 4.0},
            "stage_durations_p99": {K: 4.0},
        }).encode()

    data = summary([4.0], [0, 0])
    assert data == summary([4.0, 4.0], [0, 1]) == summary([4.0], [0, None])
    rows = project(data, client=CLIENT, server=SERVER)
    assert len(rows) == 8
    assert rows["/latency_p50"]["observed"] == {"state": "absent"}
    stage = rows[STAGE]
    assert stage["source"] == {
        "format": "omni.diffusion.serving",
        "pointer": STAGE,
        "digest": hashlib.sha256(data).hexdigest(),
    }
    assert stage["observed"] == {"state": "nonzero", "value": 4.0}
    assert stage["interpretation_basis"] == {
        "source": "user_declared", "client": CLIENT, "server": SERVER,
    }
    assert stage["interpretation"] == {
        "unit": "s", "stat": "mean", "clock": "reported_stage",
        "population": "successful_entries_reporting_K", "sample_count": None,
    }
    assert set(stage["cannot_infer"]) == {
        "coverage", "independent_timing_count", "dit_only", "critical_path_share", "speedup"
    }
    assert set(stage["missing"]) == {
        "per_stage_count", "request_alignment", "timing_event_ids", "timing_boundary"
    }
    assert stage["next"] == "inspect_matched_request_spans"
    assert rows["/latency_mean"]["interpretation"]["sample_count"] == 2
    assert "server" not in rows["/latency_mean"]["interpretation_basis"]


@pytest.mark.parametrize("client,server", [
    (None, None), (None, SERVER), ({"revision": CLIENT["revision"]}, SERVER),
    (CLIENT, None), (CLIENT, {"revision": SERVER["revision"]}),
    (CLIENT, {"pipeline": SERVER["pipeline"], "method": "diffuse"}),
])
def test_declarations_are_independent_and_never_change_facts(client, server):
    data = json.dumps({"completed_requests": 1, "latency_mean": 3,
                       "stage_durations_mean": {K: 1}, **CLIENT, **SERVER}).encode()
    full = project(data, client=CLIENT, server=SERVER)
    partial = project(data, client=client, server=server)
    for pointer, row in partial.items():
        assert row["source"] == full[pointer]["source"]
        assert row["observed"] == full[pointer]["observed"]
        if pointer.startswith("/stage_") or client != CLIENT:
            assert "interpretation" not in row and "interpretation_basis" not in row
            assert all(key not in json.dumps(row) for key in (
                '"unit"', '"stat"', '"clock"', '"population"', "reported_stage", "sample_count",
            ))
        elif pointer == "/latency_mean":
            assert row == full[pointer]


def test_mixed_units_and_private_fields_stay_out_of_the_projection():
    raw = json.dumps({
        "completed_requests": 2,
        "stage_durations_mean": {K: 1.25, "queue_wait_ms": 0.5, "dit": 2,
                                 "private": {"private": ["private", 123456]}},
        "stage_durations_p50": {"stage_0_gen_ms": 1000},
        "stage_durations_p99": None,
        "request_errors": [{"error": "private"}], "private": ["private"],
    }).encode()
    result = interpret_omni_report(raw, client=CLIENT, server=SERVER).to_dict()
    assert result["uninterpreted"] == {
        "root": 2, "stage_durations_mean": 3, "stage_durations_p50": 1, "stage_durations_p99": 0,
    }
    assert result["containers"]["stage_durations_p99"] == "null"
    text = json.dumps(result)
    for token in ("private", "123456", "queue_wait", "stage_0_gen", '"dit"', "request_errors"):
        assert token not in text
    assert project(raw, client=CLIENT, server=SERVER)[STAGE]["observed"]["value"] == 1.25


def test_exports_do_not_share_source_declarations_or_mutate_the_report():
    data = b'{"completed_requests":1,"latency_mean":3}'
    report = interpret_omni_report(data, client=CLIENT)
    result = report.to_dict()
    result["observations"][0]["interpretation_basis"]["client"].clear()
    result["uninterpreted"].clear()
    latency = next(row for row in result["observations"]
                   if row["source"]["pointer"] == "/latency_mean")
    assert latency["interpretation_basis"]["client"] == CLIENT
    assert report.to_dict()["observations"][0]["interpretation_basis"]["client"] == CLIENT
    assert report.uninterpreted["root"] == 0


def test_absent_null_zero_and_unknown_success_count_are_distinct():
    data = json.dumps({
        "completed_requests": 2, "failed_requests": None, "latency_mean": 0,
        "stage_durations_mean": {K: 0}, "stage_durations_p99": {K: None},
    }).encode()
    rows = project(data, client=CLIENT, server=SERVER)
    assert rows["/latency_mean"]["interpretation"]["sample_count"] == 2
    assert rows["/failed_requests"]["observed"] == {"state": "null", "value": None}
    assert rows[STAGE]["observed"] == {"state": "zero", "value": 0}
    assert rows[STAGE]["interpretation"]["sample_count"] is None
    assert rows[f"/stage_durations_p99/{K}"]["observed"] == {"state": "null", "value": None}
    assert rows[f"/stage_durations_p50/{K}"]["observed"] == {"state": "absent"}
    assert interpret_omni_report(data).containers["stage_durations_p50"] == "absent"

    for completed in ({}, {"completed_requests": None}):
        raw = json.dumps({**completed, "latency_mean": 10, "stage_durations_mean": {K: 2}}).encode()
        for key in ("/latency_mean", STAGE):
            row = project(raw, client=CLIENT, server=SERVER)[key]
            assert "interpretation" not in row and "completed_requests" in row["missing"]


@pytest.mark.parametrize("stat", ["mean", "p50", "p99"])
def test_zero_success_requires_empty_stage_containers(stat):
    field = f"stage_durations_{stat}"
    project(json.dumps({"completed_requests": 0, field: {}}).encode())
    for stage in ({"other_stage": 1}, {K: None}, {"other_stage": None}):
        raw = json.dumps({"completed_requests": 0, field: stage}).encode()
        with pytest.raises(ValueError, match="^inconsistent_metrics$"):
            interpret_omni_report(raw)


def test_zero_success_keeps_raw_zero_without_latency_statistics():
    raw = b'{"completed_requests":0,"failed_requests":1,"latency_mean":0}'
    row = project(raw, client=CLIENT)["/latency_mean"]
    assert row["observed"] == {"state": "zero", "value": 0}
    assert "interpretation" not in row and "interpretation_basis" not in row


@pytest.mark.parametrize("fields", [
    {"completed_requests": True}, {"completed_requests": 1.0}, {"failed_requests": -1},
    {"latency_p50": -0.1}, {"latency_p99": False}, {"latency_mean": "private"},
    {"stage_durations_mean": []}, {"stage_durations_p99": {K: False}},
    {"stage_durations_p50": {K: -1}}, {"completed_requests": 0, "latency_p99": 1},
    {"completed_requests": 0, "stage_durations_mean": {K: 0}},
])
def test_invalid_fields_are_rejected_even_without_a_source(fields):
    errors = "^(invalid_metric|invalid_container|inconsistent_metrics)$"
    with pytest.raises(ValueError, match=errors):
        interpret_omni_report(json.dumps(fields).encode())


@pytest.mark.parametrize("sources", [
    {"client": {**CLIENT, "script": "private"}}, {"server": {"revision": "unknown"}},
    {"server": {**SERVER, "pipeline": "unregistered"}}, {"server": {"method": "other"}},
    {"client": {"revision": "30fd6e65-other"}}, {"client": {**CLIENT, "url": "private"}},
])
def test_unsupported_or_conflicting_source_is_rejected(sources):
    with pytest.raises(ValueError, match="^unsupported_source$"):
        interpret_omni_report(b"{}", **sources)


@pytest.mark.parametrize("raw", [
    b'{"ignored":{"private":1,"private":2}}', b'{"x":0,"\\u0078":1}', b'{}{}', b'[]',
    b'{"private":-Infinity}', b'{"x":[NaN]}', b'{"x":1e9999}', b'{"latency_mean":-1e-999}',
    b'{"x":"\xff"}', b'{"x":', b'{"x":' + b'[' * 32 + b']' * 32 + b'}',
    b'{"x":[' + b'0,' * 99_998 + b'0]}',
    b'{"x":' + b'9' * 500 + b'}',
])
def test_malformed_or_over_budget_unknown_branches_are_not_ignored(raw):
    with pytest.raises(ValueError, match="^invalid_report$"):
        interpret_omni_report(raw)


def test_json_budget_counts_values_and_skips_delimiters_inside_strings():
    odd = json.dumps({"x": ['\\"]{,:[' * 100]}).encode()
    assert interpret_omni_report(odd).uninterpreted["root"] == 1
    interpret_omni_report(b'{"x":' + b'[' * 31 + b']' * 31 + b'}')
    interpret_omni_report(b'{"x":[' + b'0,' * 99_997 + b'0]}')
