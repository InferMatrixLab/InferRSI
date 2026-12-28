"""Offline consistency and publication boundaries for the Qwen3 A2 Case Trace."""
import json
from statistics import median
from xml.etree import ElementTree

import pytest
from jsonschema import Draft202012Validator

from tools.evidence import case_catalog, trace_view

CASE = "qwen3_32b_a2"
ROOT = trace_view.ROOT / "trace" / CASE
SVG = "{http://www.w3.org/2000/svg}"


def test_paired_curve_is_review_only():
    case, = [c for c in trace_view.build(trace_view.ROOT)["cases"] if c["case_id"] == CASE]
    schema = json.loads((ROOT.parent / "case_trace.schema.json").read_bytes())
    Draft202012Validator(schema).validate(case)
    assert case["source"] == "exploratory" and case["verification"] == "reported_snapshot"
    assert case["allowed_use"] == "review_only" and case["eligible_for_evolver"] is False
    assert case["verdict"] is case["profile"] is case["split"] is None
    assert "latency_objectives_unmet" in case["exclusion_reasons"]
    path = case["search_path"]
    assert path["source"] == "reconstructed" and path["search_space"]["state"] == "partial"
    assert path["retrievals"] == []
    assert len(case["attempts"]) == len(case["controls"]) == len(path["iterations"]) == 18
    assert case["coverage"]["measured_attempts"] == 18
    retained = "initial"
    for n, (control, candidate, step) in enumerate(
        zip(case["controls"], case["attempts"], path["iterations"], strict=True), 1
    ):
        assert candidate["extensions"]["control_id"] == control["attempt_id"]
        assert candidate["extensions"]["local_evaluation"] == ("FAIL" if n <= 16 else "PASS")
        assert control["round"] == candidate["round"] == step["round"] == n
        assert control["candidate_id"] == retained
        assert candidate["candidate_id"] == step["decision"]["candidate_id"]
        expected = "rejected" if n == 6 else "adopted"
        assert candidate["decision"] == step["decision"]["outcome"] == expected
        if expected == "adopted":
            retained = candidate["candidate_id"]
        assert candidate["option_ids"] == step["candidates"][0]["option_ids"]
        for arm in (control, candidate):
            ext = arm["extensions"]
            assert ext["checked_sequences"] == ext["exact_sequences"] == 3 * 253
            if n >= 9:
                assert ext["checked_tokens"] == ext["exact_tokens"] == 3 * 253 * 262
            assert arm["verdict"] is None
            assert arm["quality_verdict"] is arm["performance_verdict"] is None
            assert [m["name"] for m in arm["metrics"]] == ["ttft", "tpot", "e2e"]
            for metric in arm["metrics"]:
                runs = metric["extensions"]["run_means_ms"]
                assert len(runs) == 3 and min(runs) > 0
                assert metric["unit"] == "ms" and metric["value"] == median(runs)
    assert not any(key in json.dumps(case) for key in (
        "/home/", "/dataset/", "/Users/", "127.0.0.1", "token_ids", "request_id",
        "redacted-credential", "command", "prompt",
    ))


def test_each_segment_matches_its_metric_and_paired_table_row():
    case = json.loads((ROOT / "case_trace.json").read_bytes())
    figure = ElementTree.parse(ROOT / "latency.svg")
    panels = figure.findall(f".//{SVG}g[@data-metric]")
    assert [p.get("data-metric") for p in panels] == ["ttft", "tpot", "e2e"]
    table = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    for i, (control, trial) in enumerate(zip(case["controls"], case["attempts"], strict=True)):
        names = f'{control["candidate_id"]} → {trial["candidate_id"]}'
        values = []
        for panel, base, candidate in zip(
            panels, control["metrics"], trial["metrics"], strict=True
        ):
            key = panel.get("data-metric")
            assert key == base["name"] == candidate["name"]
            assert panel.find(f"{SVG}text").text == key.upper()
            segments = panel.findall(f"{SVG}g")
            assert len(segments) == 18
            segment = segments[i]
            assert segment.get("data-control") == control["attempt_id"]
            assert segment.get("data-candidate") == trial["attempt_id"]
            left, right, name = segment.findall(f"{SVG}text")
            assert name.text == trial["candidate_id"]
            assert float(left.get("x")) < float(name.get("x")) < float(right.get("x"))
            fmt = ",.0f" if key == "e2e" else ",.1f"
            assert left.text == format(base["value"], fmt)
            assert right.text == format(candidate["value"], fmt)
            values.append(f'{base["value"]:,.3f} → {candidate["value"]:,.3f}')
        assert f"| {i + 1} | {names} | " + " | ".join(values) + " |" in table


def test_snapshot_requires_reviewed_bytes(tmp_path):
    entry = json.loads((ROOT / "case.json").read_bytes())
    target = tmp_path / "trace" / CASE / "case_trace.json"
    target.parent.mkdir(parents=True)
    raw = (ROOT / target.name).read_bytes().replace(b"\r\n", b"\n")
    target.write_bytes(raw.replace(b"\n", b"\r\n"))
    assert case_catalog.qwen3_snapshot(tmp_path, entry) == json.loads(raw)
    target.write_bytes(raw.replace(b'"review_only"', b'"other"'))
    with pytest.raises(ValueError, match="Unreviewed"):
        case_catalog.qwen3_snapshot(tmp_path, entry)
    target.write_bytes(raw + b" " * (128 * 1024 + 1 - len(raw)))
    with pytest.raises(ValueError, match="Oversized"):
        case_catalog.qwen3_snapshot(tmp_path, entry)
    with pytest.raises(ValueError, match="Expected"):
        case_catalog.qwen3_snapshot(tmp_path, {**entry, "case_id": "other"})
