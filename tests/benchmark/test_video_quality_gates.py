"""Supervised rule-gate routes, target subsets and read-only evidence assessment."""

import shutil
import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path

import pytest

from inferrsi.apps.workflows.video_quality import prepare, register
from inferrsi.benchmark.artifacts import sha256, write_json
from inferrsi.benchmark.validators import vbench, video_rules
from tests.benchmark.test_vbench_fixed_target import (
    make_plan,
    quality_fixture,  # noqa: F401
    run_fixture,
)


@pytest.fixture
def gates_fixture(quality_fixture, monkeypatch, request):  # noqa: F811 -- shared fixture
    old, baseline, candidate, cache, output = quality_fixture
    adapter = old.parent / "adapter"
    if getattr(request, "param", None) == "subset":
        metadata = old.parent / "upstream/vbench/VBench_full_info.json"
        write_json(metadata, [{**entry, "dimension": ["scene"]}
                              for entry in vbench.read(metadata)])
    # CPU-only synthetic outputs. The real observe_output/array metrics are tested separately.
    (adapter / "generate.py").write_text(
        "import argparse,json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser()\n"
        "for n in ('candidate','request','result'): p.add_argument('--'+n,required=True)\n"
        "a=p.parse_args(); r=json.loads(Path(a.request).read_text())\n"
        "c=json.loads((Path(a.candidate)/'config.json').read_text())\n"
        "if not c.get('no_media'): Path(r['output']).write_text(json.dumps(c))\n"
        "o={'version':'video-output-gates-v1','shape':c.get('shape',[8,8,8,3]),"
        "'dtype':c.get('dtype','uint8'),'nonfinite_count':c.get('nonfinite',0)}\n"
        "Path(a.result).write_text(json.dumps({'identity':r['identity'],'inference_device':'cpu','output_observation':o}))\n")
    monkeypatch.setattr(video_rules, "__file__", str(Path(__file__).parents[1]
                                                   / "fixtures/video_screen.py"))
    protocol = old.parent / "gates-protocol"
    thresholds = ({} if getattr(request, "param", None) == "defaults" else
                  dict(min_psnr_db=45, min_ssim=0.995,
                       min_sharpness_ratio=0.2, max_style_distance=0.25))
    loss = 1 if getattr(request, "param", None) == "explicit_loss" else None
    prepare(Namespace(output=protocol, adapter=adapter, vbench_root=old.parent / "upstream",
                      profile=old.parent / "profile.json", metadata=None,
                      prompt_count=2, seed_count=1, first_seed=42, selection_seed=19,
                      max_loss_pct=loss, scorer_python=Path(sys.executable), scorer_runtime_root=[],
                      quality_mode="gates", output_dtype="uint8", **thresholds))
    return protocol, baseline, candidate, cache, output


def test_cli_defaults_and_gates_still_require_output_dtype(tmp_path):
    parser = ArgumentParser()
    register(parser.add_subparsers())
    args = parser.parse_args(["video-quality", "prepare", "--adapter", "adapter",
                              "--vbench-root", "vbench", "--profile", "profile.json",
                              "--output", str(tmp_path / "new"), "--prompt-count", "50",
                              "--selection-seed", "19"])
    assert args.quality_mode == "gates" and args.max_loss_pct is None
    assert args.seed_count == 1 and args.risk_pct is None
    assert (args.min_psnr_db, args.min_ssim, args.min_sharpness_ratio,
            args.max_style_distance) == (30, 0.95, 0.80, 0.10)
    with pytest.raises(ValueError, match="Declare the pre-encoding output dtype"):
        prepare(args)
    overrides = parser.parse_args([
        "video-quality", "prepare", "--adapter", "adapter", "--vbench-root", "vbench",
        "--profile", "profile.json", "--output", str(tmp_path / "override"),
        "--prompt-count", "50", "--selection-seed", "19", "--max-loss-pct", "2",
        "--min-psnr-db", "35", "--min-ssim", "0.97", "--min-sharpness-ratio", "0.9",
        "--max-style-distance", "0.05"])
    assert (overrides.max_loss_pct, overrides.min_psnr_db, overrides.min_ssim,
            overrides.min_sharpness_ratio, overrides.max_style_distance) == (
                2, 35, 0.97, 0.9, 0.05)
    overrides.min_ssim = 1.1
    with pytest.raises(ValueError, match="Invalid output gate range"):
        prepare(overrides)
    args.risk_pct = 1
    with pytest.raises(ValueError, match="do not use --risk-pct"):
        prepare(args)


@pytest.mark.parametrize("gates_fixture", ["defaults"], indirect=True)
def test_omitted_thresholds_are_frozen_and_allow_three_percent_fallback(gates_fixture):
    plan = vbench.read(gates_fixture[0] / "quality.json")
    assert plan["max_loss_pct"] == 3
    assert plan["threshold_source"] == "rule_gates_default"
    assert plan["output_gates"] == {
        "min_psnr_db": 30, "min_ssim": 0.95, "min_sharpness_ratio": 0.80,
        "max_style_distance": 0.10, "output_dtype": "uint8", "black_level": 0,
    }
    write_json(gates_fixture[2] / "config.json", {"quality": 0.98, "latency": 5})
    result = run_fixture(gates_fixture)
    assert result["verdict"] == "PASS", result
    assert result["vbench_status"] == "performed"
    assert result["relative_loss_pct"] == pytest.approx(2)
    assert assessment(gates_fixture, result)["verdict"] == "PASS"


@pytest.mark.parametrize("gates_fixture", ["explicit_loss"], indirect=True)
def test_explicit_loss_and_output_threshold_overrides_remain_frozen(gates_fixture):
    plan = vbench.read(gates_fixture[0] / "quality.json")
    assert plan["max_loss_pct"] == 1 and plan["threshold_source"] == "explicit_user"
    assert plan["output_gates"] == {
        "min_psnr_db": 45, "min_ssim": 0.995, "min_sharpness_ratio": 0.2,
        "max_style_distance": 0.25, "output_dtype": "uint8", "black_level": 0,
    }
    write_json(gates_fixture[2] / "config.json", {"quality": 0.98, "latency": 5})
    result = run_fixture(gates_fixture)
    assert result["verdict"] == "FAIL", result
    assert result["relative_loss_pct"] == pytest.approx(2)
    assert assessment(gates_fixture, result)["verdict"] == "FAIL"


def assessment(fixture, result):
    return vbench.assess(vbench.read(fixture[0] / "quality.json"),
                         Path(result["baseline_evidence"]).parent,
                         Path(result["candidate_evidence"]).parent,
                         result["baseline_identity"], result["candidate_identity"])


def test_infrastructure_failure_keeps_rule_basis_and_never_passes(gates_fixture, monkeypatch):
    from inferrsi.apps.workflows.video_quality import run

    protocol, baseline, candidate, cache, output = gates_fixture

    def unavailable(*args, **kwargs):
        raise ValueError("synthetic unavailable worker")

    monkeypatch.setattr("inferrsi.benchmark.video_quality.evaluate", unavailable)
    result = run(Namespace(result=output / "result.json", cache=cache, candidate=candidate,
                           baseline=baseline, side="candidate", phase="search", attempt="r1"),
                 protocol)
    assert result["verdict"] == "INCONCLUSIVE" and result["quality_passed"] is None
    assert result["assessment_basis"] == video_rules.VERSION


def test_pixels_skip_all_vbench_scoring_resume_and_independent_final(gates_fixture, tmp_path,
                                                                   monkeypatch):
    write_json(gates_fixture[2] / "config.json", {"quality": 1, "latency": 5})
    result = run_fixture(gates_fixture)
    assert result["verdict"] == "PASS"
    assert result["vbench_status"] == "not_performed"
    assert result["statistical_risk"] == {"status": "not_used", "spent": 0}
    plan = vbench.read(gates_fixture[0] / "quality.json")
    assert plan["max_loss_pct"] == 3 and plan["threshold_source"] == "rule_gates_default"
    assert "sequential" not in plan
    assert not list(gates_fixture[3].rglob("steps/score"))
    assert not list(gates_fixture[4].rglob("steps/score"))
    paths = {p: p.stat().st_mtime_ns for root in gates_fixture[3:]
             for p in root.rglob("execution.json") if "context-probes" not in p.parts}
    assert run_fixture(gates_fixture)["verdict"] == "PASS"
    assert {p: p.stat().st_mtime_ns for p in paths} == paths
    final = run_fixture(gates_fixture, phase="final", attempt="final-1",
                        directory=tmp_path / "final")
    assert final["candidate_identity"] != result["candidate_identity"]
    assert final["candidate_evidence"] != result["candidate_evidence"]
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: pytest.fail("offline process"))
    assert assessment(gates_fixture, result)["verdict"] == "PASS"
    # The retained copy works without either original run directory.
    copied = tmp_path / "relocated"
    shutil.copytree(gates_fixture[4], copied)
    shutil.rmtree(Path(result["baseline_evidence"]).parent)
    shutil.rmtree(Path(result["candidate_evidence"]).parent)
    assert vbench.assess(vbench.read(gates_fixture[0] / "quality.json"),
                         copied / "baseline-evidence", copied / "candidate-evidence",
                         result["baseline_identity"], result["candidate_identity"])[
                             "verdict"] == "PASS"


@pytest.mark.parametrize("defect", [{"black": True}, {"sharpness": 0}, {"style": 0.8},
                                   {"nonfinite": 1, "no_media": True}, {"dtype": "float32"},
                                   {"shape": [1, 8, 8, 3]}])
def test_first_defect_rejects_and_stops_future_generation(gates_fixture, defect):
    write_json(gates_fixture[2] / "config.json", {"quality": 1, "latency": 5, **defect})
    result = run_fixture(gates_fixture)
    assert result["verdict"] == "FAIL", result
    assert result["reason"] == "output_defect"
    assert result["completed"] == {"videos": 1, "dimensions": 0}
    assert len(list((gates_fixture[4] / "candidate-quality/steps").glob("generate-*"))) == 1
    assert not list(gates_fixture[4].rglob("steps/score"))
    assert assessment(gates_fixture, result)["verdict"] == "FAIL"


@pytest.mark.parametrize("quality,verdict", [(0.995, "PASS"), (0.98, "PASS"),
                                            (0.96, "FAIL")])
def test_fallback_scores_complete_target_reuses_generated_media(gates_fixture, quality, verdict):
    write_json(gates_fixture[2] / "config.json", {"quality": quality, "latency": 5})
    result = run_fixture(gates_fixture)
    assert result["verdict"] == verdict, result
    assert result["vbench_status"] == "performed"
    assert result["completed"] == {"videos": 2, "dimensions": 16}
    assert result["relative_loss_pct"] == pytest.approx((1 - quality) * 100)
    paths = {p: p.stat().st_mtime_ns for root in gates_fixture[3:]
             for p in root.rglob("execution.json") if "context-probes" not in p.parts}
    assert run_fixture(gates_fixture)["verdict"] == verdict
    assert {p: p.stat().st_mtime_ns for p in paths} == paths
    assert assessment(gates_fixture, result)["verdict"] == verdict


@pytest.mark.parametrize("gates_fixture", ["subset"], indirect=True)
def test_fallback_with_uncovered_dimensions_has_a_valid_subset_total(gates_fixture):
    result = run_fixture(gates_fixture)
    assert result["verdict"] == "PASS", result
    assert result["completed"] == {"videos": 2, "dimensions": 1}
    assert result["comparison_dimensions"] == ["scene"]
    assert result["baseline"]["quality"] is None
    assert result["baseline"]["dimensions"]["color"] is None
    assert len(result["baseline"]["omitted_dimensions"]) == 15
    assert result["relative_loss_pct"] == pytest.approx(0.5)
    assert assessment(gates_fixture, result)["verdict"] == "PASS"


@pytest.mark.parametrize("change", ["media", "observation", "missing_hash", "route"])
def test_malformed_retained_gates_cannot_accept(gates_fixture, change):
    write_json(gates_fixture[2] / "config.json", {"quality": 1, "latency": 5})
    result = run_fixture(gates_fixture)
    root = Path(result["candidate_evidence"]).parent
    manifest = vbench.read(root / "completed.json")
    observation = "steps/generate-000000/result.json"
    if change == "missing_hash":
        manifest["evidence"].pop(observation)
    elif change == "route":
        manifest.pop("mode")
    elif change == "media":
        next(root.rglob("*.mp4")).write_text("corrupt")
    else:
        value = vbench.read(root / observation)
        value["output_observation"]["nonfinite_count"] = 1
        write_json(root / observation, value)
        manifest["evidence"][observation] = sha256(root / observation)
    write_json(root / "completed.json", manifest)
    assert assessment(gates_fixture, result)["verdict"] == "INCONCLUSIVE"


def test_partial_target_uses_baseline_mask_and_never_zero_fills():
    plan = make_plan(metadata=[{"prompt_en": "scene", "dimension": ["scene"]}],
                     prompt_count=1, allow_missing_dimensions=True)
    scores = {d: [None, []] for d in vbench.DIMENSIONS}
    scores["scene"] = [1, []]
    baseline = vbench.aggregate(plan, scores)
    assert baseline["quality"] is None and baseline["total"] == 1
    scores["scene"][0] = 0.99
    # A dimension newly available in the candidate cannot change the baseline mask.
    scores["color"] = [0, []]
    candidate = vbench.aggregate(plan, scores)
    result = vbench.compare_aggregates(plan, baseline, candidate)
    assert result["verdict"] == "PASS"
    assert result["comparison_dimensions"] == ["scene"]
    assert result["candidate"]["total"] == 0.99
    scores["scene"][0] = None
    assert vbench.compare_aggregates(plan, baseline, vbench.aggregate(plan, scores))[
        "reason"] == "candidate_dimension_unavailable"
    empty = vbench.aggregate(plan, {d: [None, []] for d in vbench.DIMENSIONS})
    assert vbench.compare_aggregates(plan, empty, candidate)["verdict"] == "INCONCLUSIVE"


def test_complete_partial_aggregate_equals_classic_aggregate():
    plan = make_plan()
    scores = {d: [0.9, []] for d in vbench.DIMENSIONS}
    full = vbench.aggregate(plan, scores)
    subset = vbench.aggregate({**plan, "missing_dimension_policy": "baseline_available"}, scores)
    assert {key: subset[key] for key in full} == full


def test_project_session_performance_first_and_rule_gate_final(gates_fixture, capsys):
    from inferrsi.apps.cli import main
    from inferrsi.harness.manager import read_session_records
    from tests.apps.test_video_quality_session import start, submit

    root = start(gates_fixture, capsys)
    source = gates_fixture[2]
    write_json(source / "config.json", {"quality": 1, "latency": 11})
    slow = submit(root, source, capsys)
    assert slow["assessment"]["reason"] == "performance_gate_not_met"
    assert not (root / "quality-cache").exists()
    write_json(source / "config.json", {"quality": 1, "latency": 5})
    fast = submit(root, source, capsys)
    assert fast["assessment"]["verdict"] == "PASS"
    assert main(["session", "final", "--directory", str(root),
                 "--reason", "Synthetic gate search complete"]) == 0
    capsys.readouterr()
    _, state, _ = read_session_records(root)
    assert state["final"]["assessment"]["verdict"] == "PASS"
    assert not list((root / "quality-cache").rglob("steps/score"))
