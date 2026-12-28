"""Qwen HTTP baseline evidence is distinct from the three-round offline journey."""

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from inferrsi.apps.views.qwen_http_trace import baseline_case
from tests.benchmark.test_qwen_http import SPEC, digest, fixture_ci, put
from tools.evidence.task_profile import project

SCHEMA = Path(__file__).resolve().parents[2] / "trace/case_trace.schema.json"
VALIDATOR = Draft202012Validator(json.loads(SCHEMA.read_bytes()))


def test_http_baseline_is_one_control_without_an_optimization_verdict(tmp_path):
    root = tmp_path / "clean"
    fixture_ci(root, tmp_path / "private-sentinel", latency=2.5)
    (root / "optimization.py").write_text('raise SystemExit("untrusted")', encoding="utf-8")
    (root / "performance/server.log").write_text("private-sentinel", encoding="utf-8")
    (root / "image.png").write_bytes(b"private-sentinel")
    case = baseline_case(root)
    VALIDATOR.validate(case)
    assert case["case_id"] == "qwen_image_http" and case["source"] == "diagnostic"
    assert case["allowed_use"] == "review_only" and not case["eligible_for_evolver"]
    assert case["verification"] == "receipt_checked" and case["verdict"] is None
    assert case["profile"] is case["search_path"] is None and not case["attempts"]
    assert case["coverage"]["controls"] == 1 and case["coverage"]["measured_attempts"] == 0
    control, = case["controls"]
    assert control["phase"] == "control" and control["quality_verdict"] == "PASS"
    assert control["performance_verdict"] is control["verdict"] is None
    assert [(m["name"], m["value"], m["unit"]) for m in control["metrics"]] == [
        ("latency_median", 2.5, "s"), ("ssim", 0.99, None), ("psnr", 40, "dB"),
    ]
    assert case["extensions"] == {
        "task_id": SPEC["id"], "revision": SPEC["revision"],
        "model_revision": SPEC["model_revision"],
        "receipt_sha256": digest(root / "receipt.json"), "requests": 6, "warmups": 2,
        "min_reduction_pct": 50, "min_ssim": 0.99, "min_psnr_db": 40,
    }
    text = json.dumps(case, allow_nan=False)
    for private in ("private-sentinel", "/engine", "127.0.0.1", "command", "python", "prompt",
                    "image.png", "server.log", "assets", "checkout"):
        assert private not in text


def test_profile_and_perfect_psnr_do_not_supply_extra_measurements(tmp_path):
    root = tmp_path / "clean"
    fixture_ci(root, tmp_path, ssim=1, psnr="inf")
    clock = project({
        "task_id": SPEC["id"], "label": "HTTP test", "source": "measured", "duration_ms": 20,
        "spans": [{"id": "cli", "parent": None, "group": "Harness", "component": "CLI",
                   "label": "Launch", "round": "B0", "kind": "other", "start_ms": 1, "end_ms": 20}],
    })
    bound = {**clock, "log": "private-sentinel", "receipt_sha256": digest(root / "receipt.json")}
    case = baseline_case(root, profile=bound)
    VALIDATOR.validate(case)
    assert case["profile"] == clock and case["coverage"]["profile"] == "measured"
    control, = case["controls"]
    assert control["extensions"]["psnr_db"] == "inf"
    assert [m["name"] for m in control["metrics"]] == ["latency_median", "ssim"]
    assert "private-sentinel" not in json.dumps(case, allow_nan=False)


@pytest.mark.parametrize("name", SPEC["reference_files"])
def test_all_pinned_files_are_required_and_checked(tmp_path, name):
    root = tmp_path / "clean"
    fixture_ci(root, tmp_path)
    path = root / name
    if name == "receipt.json":
        receipt = json.loads(path.read_bytes())
        receipt["patch_sha256"] = "a" * 64
        put(root, name, receipt)
    else:
        path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="HTTP baseline"):
        baseline_case(root)
    path.unlink()
    with pytest.raises(ValueError, match="HTTP baseline"):
        baseline_case(root)


@pytest.mark.parametrize("options", [{"skip": True}, {"ssim": 0.98}, {"patch": "nonempty"}])
def test_hashes_cannot_authorize_a_skipped_failed_or_patched_baseline(tmp_path, options):
    root = tmp_path / "clean"
    fixture_ci(root, tmp_path, **options)
    with pytest.raises(ValueError, match="HTTP baseline"):
        baseline_case(root)


def test_does_not_follow_evidence_links_even_when_the_recorded_bytes_match(tmp_path):
    root = tmp_path / "clean"
    fixture_ci(root, tmp_path)
    original = root / "performance"
    moved = original.rename(tmp_path / "elsewhere")
    try:
        original.symlink_to(moved, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks unavailable")
    with pytest.raises(ValueError, match="HTTP baseline"):
        baseline_case(root)


def test_http_clock_binds_to_exact_receipt_and_task(tmp_path):
    from tools.evidence.trace_view import ROOT, build

    root = tmp_path / "baseline"
    fixture_ci(root, tmp_path)
    clock = {"task_id": SPEC["id"], "source": "measured", "label": "Run",
             "receipt_sha256": digest(root / "receipt.json"), "duration_ms": 3, "spans": []}
    path = tmp_path / "profile.json"
    put(tmp_path, path.name, clock)
    with pytest.raises(ValueError, match="requires --qwen-http"):
        build(ROOT, http_profile=path)
    case = build(ROOT, qwen_http=root, http_profile=path)["cases"][0]
    assert case == baseline_case(root, profile=clock)
    for bad in ({"receipt_sha256": "0" * 64}, {"task_id": "other"}, {"source": "simulated"}):
        put(tmp_path, path.name, {**clock, **bad})
        with pytest.raises(ValueError, match="same receipt"):
            build(ROOT, qwen_http=root, http_profile=path)


def test_complete_performance_samples_must_match_median_and_count(tmp_path):
    root = tmp_path / "baseline"
    fixture_ci(root, tmp_path, latency=1)
    parent = {"id": "perf", "parent": None, "group": "Experiment", "component": "HTTP",
              "label": "Client", "round": "B0", "kind": "performance",
              "start_ms": 0, "end_ms": 6000}
    rows = [{**parent, "id": str(i), "kind": "request", "parent": "perf",
             "start_ms": i * 1000, "end_ms": (i + 1) * 1000} for i in range(6)]
    profile = {"task_id": SPEC["id"], "source": "measured", "label": "Measured",
               "receipt_sha256": digest(root / "receipt.json"), "duration_ms": 6000,
               "spans": [parent, *rows]}
    assert baseline_case(root, profile=profile)["profile"]
    with pytest.raises(ValueError, match="intervals disagree"):
        baseline_case(root, profile={**profile, "spans": [parent, *rows[:-1]]})
    for row in rows:
        row["end_ms"] -= 100
    with pytest.raises(ValueError, match="intervals disagree"):
        baseline_case(root, profile=profile)


def test_catalog_includes_one_reviewed_910b2_snapshot(tmp_path):
    from tools.evidence.case_catalog import http_snapshot
    from tools.evidence.trace_view import ROOT, build

    def http_cases(result):
        return [c for c in result["cases"] if c["case_id"] == "qwen_image_http"]

    case, = http_cases(build(ROOT))
    VALIDATOR.validate(case)
    assert case["verification"] == "reported_snapshot"
    assert case["verdict"] is None and not case["attempts"]
    assert case["extensions"]["device"] == "Ascend 910B2"
    assert case["profile"] == project(case["profile"])
    assert case["profile"]["task_id"] == case["extensions"]["task_id"] == SPEC["id"]
    requests = case["profile"]["windows"][0]["requests"]
    assert [requests[k]["count"] for k in ("warmup", "performance", "quality")] == [2, 6, 1]
    assert not any(t in json.dumps(case) for t in (
        "/data/", "/home/", "/Users/", "/tmp/", "127.0.0.1", "prompt", "command",
    ))
    root = tmp_path / "clean"
    fixture_ci(root, tmp_path)
    local, = http_cases(build(ROOT, qwen_http=root))
    assert local["verification"] == "receipt_checked" and local["profile"] is None
    folder = tmp_path / case["root"]
    folder.mkdir(parents=True)
    (folder / "case_trace.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Unreviewed"):
        http_snapshot(tmp_path, {"case_id": case["case_id"], "artifacts": ["case_trace.json"]})
