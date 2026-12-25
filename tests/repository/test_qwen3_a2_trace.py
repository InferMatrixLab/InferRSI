"""Offline consistency and publication boundaries for the Qwen3 A2 Case Trace."""
import json
from statistics import median
from xml.etree import ElementTree

import pytest
from jsonschema import Draft202012Validator

from tools.evidence import case_catalog, trace_view

CASE = "qwen3_32b_a2"
ROOT = trace_view.ROOT / "trace" / CASE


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
    assert len(case["attempts"]) == len(case["controls"]) == len(path["iterations"]) == 4
    assert case["coverage"]["measured_attempts"] == 4
    table = (ROOT / "README.md").read_text(encoding="utf-8")
    figure = ElementTree.parse(ROOT / "latency.svg")
    labels = [el.text for el in figure.iter("{http://www.w3.org/2000/svg}text")]
    previous = "initial"
    for n, (control, candidate, step) in enumerate(
        zip(case["controls"], case["attempts"], path["iterations"], strict=True), 1
    ):
        assert candidate["extensions"]["control_id"] == control["attempt_id"]
        assert candidate["extensions"]["local_evaluation"] == "FAIL"
        assert control["round"] == candidate["round"] == step["round"] == n
        assert control["candidate_id"] == previous
        previous = candidate["candidate_id"]
        assert previous == step["decision"]["candidate_id"] and previous in labels
        assert candidate["option_ids"] == step["candidates"][0]["option_ids"]
        for arm in (control, candidate):
            ext = arm["extensions"]
            assert ext["checked_sequences"] == ext["exact_sequences"] == 3 * 253
            assert arm["verdict"] is None
            assert [m["name"] for m in arm["metrics"]] == ["ttft", "tpot", "e2e"]
            for metric in arm["metrics"]:
                runs = metric["extensions"]["run_means_ms"]
                assert len(runs) == 3 and min(runs) > 0
                assert metric["unit"] == "ms" and metric["value"] == median(runs)
                label = ",.0f" if metric["name"] == "e2e" else ",.1f"
                labels.remove(format(metric["value"], label))
        for base, trial in zip(control["metrics"], candidate["metrics"], strict=True):
            assert f'{base["value"]:,.3f} → {trial["value"]:,.3f}' in table
    assert not any(key in json.dumps(case) for key in (
        "/home/", "/dataset/", "/Users/", "127.0.0.1", "token_ids", "request_id",
        "redacted-credential", "command", "prompt",
    ))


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
    with pytest.raises(ValueError, match="Expected"):
        case_catalog.qwen3_snapshot(tmp_path, {**entry, "case_id": "other"})
