"""Offline trace projections preserve source identities and evidence boundaries."""

import hashlib
import json
import re
import shutil
from collections import Counter

import pytest

from tools.evidence import trace_view as view

H3 = "20261203T135346Z-bb5499bd8788"
VATS = "qwen-vats-gvo-910b1-20261124"


@pytest.fixture(scope="module")
def review():
    return view.build(view.ROOT, record=H3, trials=VATS)


def test_inventory_preserves_review_only_sources(review):
    path = view.ROOT / "tools/evidence/evidence_inventory.json"
    inventory = json.loads(path.read_bytes())
    assert review["audit"]["evidence_bundles"] == len(inventory["bundles"])
    sources = {s["path"]: s["kind"] for s in review["sources"]}
    assert {k: v for k, v in sources.items() if k.startswith("trace/evidence/")} == {
        f"trace/evidence/{name}": entry["kind"] for name, entry in inventory["bundles"].items()
    }
    assert len(sources) == len(review["sources"])
    assert "trace/evidence" not in sources
    assert not any(key.startswith("evidence/") for key in sources)
    assert sources["trace/qwen_image"] == "protocol"
    assert sources["trace/inkling2_mini_mlx"] == "exploratory"
    assert review["allowed_use"] == "review_only" and review["audit"]["checked_hashes"] > 0
    for trace in review["cases"]:
        assert trace["split"] is None and trace["eligible_for_evolver"] is False
    qwen = next(t for t in review["cases"] if t["source"] == "qwen-a2")
    assert qwen["verification"] == "not_run" and qwen["attempts"] == []
    assert qwen["verdict"] is None


def test_h3_distinguishes_attempt_order_round_and_verdict(review):
    h3 = next(t for t in review["cases"] if t["source"] == "campaign-trace")
    assert h3["root"] == f"trace/evidence/records/{H3}"
    assert len(h3["attempts"]) == 36 and len(h3["controls"]) == 10
    assert sum(len(r["extensions"]["execution_metrics"]) for r in h3["controls"]) == 12
    assert sum(len(r["metrics"]) for r in h3["attempts"] + h3["controls"]) == 16
    row = h3["attempts"][25]
    assert (row["extensions"]["ordinal"], row["round"]) == (26, 27)
    assert row["extensions"]["log_ref"].endswith("#/iterations/25")
    assert {m["extensions"]["scenario"] for m in row["metrics"]} == {"8-step-209f", "50-step-124f"}
    assert row["decision"] == "adopted" and row["performance_verdict"] == "FAIL"
    assert h3["verdict"] == "INCONCLUSIVE" and h3["verification"] == "unverified"
    assert h3["extensions"]["delivery_accepted"] is False


def revise_h3(tmp_path, role, edit):
    root = shutil.copytree(view.ROOT / "trace/evidence/records" / H3, tmp_path / H3)
    manifest = json.loads((root / "record.json").read_bytes())
    ref = next(a for a in manifest["artifacts"] if a["role"] == role)
    path = root / ref["path"]
    data = json.loads(path.read_bytes())
    edit(data)
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    ref.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    (root / "record.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


@pytest.mark.parametrize("bad_round", [999, False, 0.0, []])
def test_h3_wrong_metric_round_rejected_even_with_matching_digest(tmp_path, bad_round):
    def edit(data):
        data["metrics"][0]["campaign_round"] = bad_round

    root = revise_h3(tmp_path, "result", edit)
    with pytest.raises(ValueError, match="no matching attempt or control"):
        view.campaign(root)


def test_campaign_only_projects_reviewed_fields(tmp_path):
    def edit(data):
        data["attempts"][0]["prompt"] = "private-sentinel"
        control = data["baseline_and_control_runs"][0]
        control.update(ordinal="private-sentinel", log="private-sentinel")
        control["metrics"][0]["payload"] = {"text": "private-sentinel"}

    trace = view.campaign(revise_h3(tmp_path, "execution", edit))
    assert "private-sentinel" not in json.dumps(trace)
    assert "ordinal" not in trace["controls"][0]
    assert trace["controls"][0]["execution_metrics"][0]["id"] == "e2e-8step-209f"
    assert trace["attempts"][0]["ordinal"] == 1


@pytest.mark.parametrize("bad", [
    {"purpose": {"text": "private-sentinel"}}, {"campaign_round": []}, {"metrics": [None]},
])
def test_invalid_control_values_are_not_projected(tmp_path, bad):
    def edit(data):
        data["baseline_and_control_runs"][0].update(bad)

    root = revise_h3(tmp_path, "execution", edit)
    with pytest.raises(ValueError):
        view.campaign(root)


def test_vats_keeps_physical_evaluations_and_final_repeats(review):
    vats = next(t for t in review["cases"] if t["source"] == "vats")
    assert vats["root"] == f"trace/evidence/{VATS}"
    rows = vats["attempts"]
    assert len(rows) == len({r["ref"] for r in rows}) == 38
    assert len({r["extensions"]["candidate_sha256"] for r in rows}) == 4
    assert Counter(r["phase"] for r in rows) == {"root": 2, "verify": 27, "final": 9}
    assert rows[0]["verdict"] == "INCONCLUSIVE" and vats["verdict"] is None


def test_vats_refuses_modified_trial_bytes(tmp_path):
    root = tmp_path / "trace/evidence" / VATS
    for name in ("plan/retained-sha256.json", "results/trials.jsonl"):
        (root / name).parent.mkdir(parents=True)
        shutil.copyfile(view.ROOT / "trace/evidence" / VATS / name, root / name)
    with (root / "results/trials.jsonl").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="Changed evidence"):
        view.vats(tmp_path, VATS)


@pytest.mark.parametrize("broken", [False, True])
def test_qwen_retains_only_safe_prefix_and_never_promotes_summary(tmp_path, broken):
    loops = [
        {"number": n, "starting_source_sha256": a * 64, "candidate_sha256": b * 64,
         "starting_ms": 12, "candidate_ms": 10, "launch_plan": "../private-sentinel"}
        for n, (a, b) in enumerate([("a", "b"), ("e" if broken else "b", "c")], 1)
    ]
    path = tmp_path / "result.json"
    path.write_text(json.dumps({"stage": "round_retest", "verdict": "INCONCLUSIVE",
                                "optimization_loops": loops, "error": "private-sentinel"}))
    result = view.qwen(path)
    assert len(result["attempts"]) == (1 if broken else 2)
    assert ("broken_chain" if broken else "interrupted") in result["exclusion_reasons"]
    assert "private-sentinel" not in json.dumps(result) and "reported_final" not in result
    assert result["eligible_for_evolver"] is False and result["verdict"] is None


@pytest.fixture
def completed_qwen():
    return {
        "stage": "finished", "verdict": "PASS", "candidate_source_sha256": "d" * 64,
        "completed_optimization_rounds": 3, "required_optimization_rounds": 3,
        "failed_seeds": [], "quality_passed": 6, "quality_total": 6,
        "group_medians_ms": {"baseline": [10, 11, 9], "candidate": [7, 8, 9]},
        "baseline_ms": 10, "candidate_ms": 8,
        "round_retests": [{"receipt": f"round-retest/loop-0{i}/verified.json",
                           "sha256": str(i) * 64} for i in range(1, 4)],
        "optimization_loops": [
            {"number": i, "starting_source_sha256": a * 64, "candidate_sha256": b * 64,
             "starting_ms": 11 - i, "candidate_ms": 10 - i}
            for i, (a, b) in enumerate(zip("abc", "bcd"), 1)
        ],
    }


def test_qwen_reported_pass_is_not_a_verified_verdict(tmp_path, completed_qwen):
    path = tmp_path / "result.json"
    doc = completed_qwen
    path.write_text(json.dumps(doc))
    summary = view.qwen(path)
    assert summary["reported_quality"] == {"passed": 6, "total": 6}
    assert summary["reported_final"] == {"baseline_ms": 10, "candidate_ms": 8}
    assert summary["reported_verdict"] == "PASS" and summary["verdict"] is None
    assert summary["eligible_for_evolver"] is False and summary["verification"] == "unverified"
    doc["candidate_ms"] = 7
    path.write_text(json.dumps(doc))
    assert "reported_final" not in view.qwen(path)


def test_failed_quality_is_a_completed_unverified_retest(tmp_path, completed_qwen):
    path = tmp_path / "result.json"
    completed_qwen.update(verdict="FAIL", quality_passed=5, failed_seeds=[42])
    path.write_text(json.dumps(completed_qwen))
    summary = view.qwen(path)
    assert summary["reported_quality"] == {"passed": 5, "total": 6}
    assert summary["reported_final"] == {"baseline_ms": 10, "candidate_ms": 8}
    assert summary["reported_verdict"] == "FAIL" and summary["verdict"] is None
    assert summary["verification"] == "unverified" and summary["eligible_for_evolver"] is False
    assert "incomplete_retest" not in summary["exclusion_reasons"]
    assert "failed_seeds" not in json.dumps(summary)


@pytest.mark.parametrize("bad", [
    {"quality_passed": 5, "failed_seeds": [42]},  # Cannot report PASS with a failed seed.
    {"verdict": "FAIL", "quality_passed": 5, "failed_seeds": []},
    {"verdict": "FAIL", "quality_passed": 4, "failed_seeds": [42, 42]},
    {"verdict": "FAIL", "quality_passed": 5, "failed_seeds": [True]},
    {"quality_total": 6.0},
])
def test_inconsistent_quality_never_supplies_a_final(tmp_path, completed_qwen, bad):
    path = tmp_path / "result.json"
    path.write_text(json.dumps({**completed_qwen, **bad}))
    summary = view.qwen(path)
    assert "incomplete_retest" in summary["exclusion_reasons"]
    assert "reported_final" not in summary and "reported_quality" not in summary


@pytest.mark.parametrize("bad", [None, [], {}, {"stage": "finished", "verdict": []}])
def test_malformed_qwen_header_is_rejected(tmp_path, bad):
    path = tmp_path / "result.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="Invalid Qwen summary"):
        view.qwen(path)


def test_reject_path_traversal_and_source_outputs(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        view.build(view.ROOT, record="../" + H3)
    with pytest.raises(ValueError):
        view.build(view.ROOT, trials="../" + VATS)
    monkeypatch.setattr(view, "ROOT", tmp_path)
    for source in ("trace", "trace/evidence", "evidence"):
        with pytest.raises(ValueError, match="outside source directories"):
            view.export({}, tmp_path / "output" / ".." / source / "generated")
        assert not (tmp_path / source).exists()


def test_export_refuses_alias_into_custom_source_tree(tmp_path):
    repo = tmp_path / "repo"
    source = repo / "trace/evidence"
    source.mkdir(parents=True)
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(source, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks unavailable")
    with pytest.raises(ValueError, match="outside source directories"):
        view.export({}, alias / "review", repo=repo)
    assert not list(source.iterdir())


def test_offline_data_round_trip_and_no_overwrite(review, tmp_path):
    out = tmp_path / "local"
    payload = {**review, "note": "</script><script>unsafe()</script> 回溯"}
    view.export(payload, out)
    html = (out / "index.html").read_text(encoding="utf-8")
    assert payload["note"] not in html
    embedded = re.search(r'<script[^>]*id="trace-data"[^>]*>(.*?)</script>', html, re.S)
    assert embedded and json.loads(embedded[1]) == payload
    with pytest.raises(FileExistsError):
        view.export({}, out)
    assert json.loads((out / "trace.json").read_bytes()) == payload
    assert (out / "index.html").read_text(encoding="utf-8") == html
