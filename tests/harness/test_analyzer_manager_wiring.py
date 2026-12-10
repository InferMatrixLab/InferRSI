"""Tests for P2-S3 (#1065 Slice 3): Manager AnalysisPolicy freeze/resume & compare wiring."""

from __future__ import annotations

import json
import shutil
import sys
from importlib.resources import files
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.workflows import benchmark_compare as compare
from inferrsi.benchmark import registry
from inferrsi.harness.analyzer import DEFAULT_ANALYSIS_POLICY, AnalysisPolicy
from inferrsi.harness.manager import (
    DiagnoseSession,
    SessionStatus,
    StartBenchmarkSession,
    run_session,
    session_runtime_identity,
)
from inferrsi.knowledge.atomic.ranking_policy import managed_ranking_policy
from tests.fixtures.service_reuse import call
from tests.fixtures.service_reuse import campaign as campaign

REPO_ROOT = Path(__file__).resolve().parents[2]
DEV02_DIR = REPO_ROOT / "tests/fixtures/analyzer/cases/dev02-confirmed-regression"
DEV_SUITE = REPO_ROOT / "tests/fixtures/analyzer/development.json"

CANDIDATE_POLICY = AnalysisPolicy("p2-reg-boost", {"paired_confirmed_regression": 1.0})


def _make_synthetic_task(tmp_path: Path) -> Path:
    task = tmp_path / "task"
    task.mkdir(parents=True)
    (task / "task.json").write_text(json.dumps({"devices": 1}), encoding="utf-8")
    (task / "TASK.md").write_text("Synthetic benchmark task", encoding="utf-8")
    (task / "baseline.py").write_text("FACTOR = 1\n", encoding="utf-8")
    (task / "optimization.py").write_text(
        "import json\n"
        "def validate_arguments(arguments):\n    assert not arguments\n    return {}\n"
        "def arguments(candidate, output, settings):\n    return [str(candidate), str(output)]\n"
        "def assess(directory, settings, execution):\n"
        "    return json.loads((directory/'measurement/result.json').read_text())\n",
        encoding="utf-8",
    )
    (task / "benchmark.py").write_text(
        "import json,runpy,sys\nfrom pathlib import Path\n"
        "value=runpy.run_path(sys.argv[1])['FACTOR']\n"
        "out=Path(sys.argv[2]);out.mkdir()\n"
        "(out/'result.json').write_text(json.dumps({'status':'completed','verdict':'PASS',"
        "'score':value,'speedup':value}))\n",
        encoding="utf-8",
    )
    return task


def _run_ordinary(request, *, task_source=None):
    return run_session(
        request,
        task_source=task_source,
        assess_packaged=lambda *_a, **_kw: {},
        ranking_policy_for=managed_ranking_policy,
    )


def test_ordinary_session_freezes_resumes_detects_tamper_and_keeps_legacy_compat(tmp_path):
    task_dir = _make_synthetic_task(tmp_path)
    sess = tmp_path / "sess-cand"
    _run_ordinary(
        StartBenchmarkSession(
            session=sess,
            task="synthetic",
            evaluation_args="",
            rounds=1,
            max_minutes=5,
            evaluation_timeout_seconds=15,
            final_reserve_seconds=15,
            condition="cand-arm",
            analysis_policy=CANDIDATE_POLICY.receipt(),
        ),
        task_source=task_dir,
    )
    plan = json.loads((sess / "plan.json").read_text(encoding="utf-8"))
    assert plan["analysis_policy"] == CANDIDATE_POLICY.receipt()
    assert plan["analysis_policy_source"] == "configuration"

    # Status and diagnose succeed against the frozen candidate.
    st = _run_ordinary(SessionStatus(session=sess))
    assert st["state"] == "active"
    ev_path = tmp_path / "diag.txt"
    ev_path.write_text("kv-sync regression observed", encoding="utf-8")
    _run_ordinary(DiagnoseSession(session=sess, bottleneck="kv-sync", evidence=ev_path))

    # Tampering analysis_policy inside plan.json fails fast (plan_digest and/or policy check).
    tampered = json.loads((sess / "plan.json").read_text(encoding="utf-8"))
    tampered["analysis_policy"]["weights"]["paired_confirmed_regression"] = 2.0
    (sess / "plan.json").write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="Frozen optimization plan changed|digest"):
        _run_ordinary(SessionStatus(session=sess))

    # Default named session freezes H0 receipt with no analysis_policy_source.
    sess_h0 = tmp_path / "sess-h0"
    _run_ordinary(
        StartBenchmarkSession(
            session=sess_h0,
            task="synthetic",
            evaluation_args="",
            rounds=1,
            max_minutes=5,
            evaluation_timeout_seconds=15,
            final_reserve_seconds=15,
            condition="h0-arm",
        ),
        task_source=task_dir,
    )
    plan_h0 = json.loads((sess_h0 / "plan.json").read_text(encoding="utf-8"))
    assert plan_h0["analysis_policy"] == DEFAULT_ANALYSIS_POLICY.receipt()
    assert "analysis_policy_source" not in plan_h0

    # Legacy plan omitting analysis_policy still resolves cleanly on status/resume.
    from inferrsi.harness.records.artifact_primitives import digest

    plan_legacy = dict(plan_h0)
    plan_legacy.pop("analysis_policy")
    new_digest = digest(plan_legacy)
    (sess_h0 / "plan.json").write_text(json.dumps(plan_legacy), encoding="utf-8")
    state_doc = json.loads((sess_h0 / "state.json").read_text(encoding="utf-8"))
    state_doc["plan_digest"] = new_digest
    (sess_h0 / "state.json").write_text(json.dumps(state_doc), encoding="utf-8")
    camp_doc = json.loads((sess_h0 / "campaign.json").read_text(encoding="utf-8"))
    camp_doc["plan_digest"] = new_digest
    (sess_h0 / "campaign.json").write_text(json.dumps(camp_doc), encoding="utf-8")
    assert _run_ordinary(SessionStatus(session=sess_h0))["state"] == "active"


def test_service_reuse_freezes_fingerprint_free_analysis_policy_and_rejects_drift(
    campaign, tmp_path
):
    root = campaign["root"]
    policy_file = tmp_path / "cand_analysis.json"
    policy_file.write_text(json.dumps(CANDIDATE_POLICY.receipt()), encoding="utf-8")

    campaign["start"].extend(["--analysis-policy-file", str(policy_file)])
    call(campaign, "start")
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "campaign.json").read_text(encoding="utf-8"))

    # Service-reuse omits all sha256/digest/fingerprint keys (configuration() only).
    assert plan["analysis_policy"] == CANDIDATE_POLICY.configuration()
    assert plan["analysis_policy_source"] == "configuration"
    assert "config_sha256" not in plan["analysis_policy"]
    assert manifest["analysis_policy"] == CANDIDATE_POLICY.configuration()
    assert manifest["analysis_policy_source"] == "configuration"

    # Normal status command succeeds cleanly.
    status_out = call(campaign, "status")
    assert status_out["state"] == "needs_baseline"

    # Drifting campaign.json from plan.json fails fast (CLI exits 2 with mismatch error).
    drifted = dict(manifest)
    drifted["analysis_policy"] = DEFAULT_ANALYSIS_POLICY.configuration()
    (root / "campaign.json").write_text(json.dumps(drifted), encoding="utf-8")
    with pytest.raises(SystemExit) as exc_drift:
        call(campaign, "status")
    assert exc_drift.value.code == 2
    assert "Frozen analysis policy differs" in campaign["capsys"].readouterr().err

    # Restoring manifest then removing analysis_policy from both preserves legacy H0 compat.
    plan_legacy = dict(plan)
    plan_legacy.pop("analysis_policy")
    plan_legacy.pop("analysis_policy_source")
    manifest_legacy = dict(manifest)
    manifest_legacy.pop("analysis_policy")
    manifest_legacy.pop("analysis_policy_source")
    (root / "plan.json").write_text(json.dumps(plan_legacy), encoding="utf-8")
    (root / "campaign.json").write_text(json.dumps(manifest_legacy), encoding="utf-8")
    assert call(campaign, "status")["state"] == "needs_baseline"


def test_profile_compare_defaults_to_frozen_plan_analysis_policy_and_allows_override(
    tmp_path, capsys
):
    case_dir = tmp_path / "dev02-copy"
    shutil.copytree(DEV02_DIR, case_dir)
    dev_suite = json.loads(DEV_SUITE.read_text(encoding="utf-8"))
    dev02 = next(c for c in dev_suite["cases"] if c["id"] == "dev02-confirmed-regression")
    bindings_sha = dev02["bindings_sha256"]
    manifest_path = case_dir / dev02["manifest"]

    # Freeze candidate H1 (paired_confirmed_regression=1.0) into campaign plan.json.
    plan = json.loads((case_dir / "plan.json").read_text(encoding="utf-8"))
    plan["schema_version"] = 3
    plan["analysis_policy"] = CANDIDATE_POLICY.configuration()
    plan["analysis_policy_source"] = "configuration"
    (case_dir / "plan.json").write_text(json.dumps(plan), encoding="utf-8")

    # Without CLI policy flags, profile compare reads frozen H1 -> kv-sync ranks #1!
    rc = main([
        "profile", "compare",
        "--directory", str(case_dir),
        "--manifest", str(manifest_path),
        "--bindings-sha256", bindings_sha,
        "--analysis-report",
    ])
    assert rc == 0
    frozen_out = json.loads(capsys.readouterr().out)
    report = frozen_out["analysis_report"]
    assert report["status"] == "available"
    assert report["hotspots"][0]["scope"] == "kv-sync"
    assert report["conditions"]["analysis_policy"] == CANDIDATE_POLICY.receipt()

    # Explicit --analysis-policy default overrides for offline counterfactual replay -> attn #1.
    rc = main([
        "profile", "compare",
        "--directory", str(case_dir),
        "--manifest", str(manifest_path),
        "--bindings-sha256", bindings_sha,
        "--analysis-report",
        "--analysis-policy", "default",
    ])
    assert rc == 0
    override_out = json.loads(capsys.readouterr().out)
    assert override_out["analysis_report"]["hotspots"][0]["scope"] == "attn"

    # Tampered frozen analysis_policy in plan.json fails fast (no silent fallback).
    bad_plan = dict(plan)
    bad_plan["analysis_policy"] = {**CANDIDATE_POLICY.receipt()}  # forbidden sha256 in service_mode
    (case_dir / "plan.json").write_text(json.dumps(bad_plan), encoding="utf-8")
    with pytest.raises(SystemExit) as excinfo:
        main([
            "profile", "compare",
            "--directory", str(case_dir),
            "--manifest", str(manifest_path),
            "--bindings-sha256", bindings_sha,
            "--analysis-report",
        ])
    assert excinfo.value.code == 2


def test_benchmarks_compare_focus_analyzer_prepare_prompt_tamper_and_evolution_overhead(
    tmp_path, monkeypatch, capsys
):
    source = tmp_path / "source/inferrsi"
    source.mkdir(parents=True)
    actual = Path(str(files("inferrsi")))
    for name in session_runtime_identity():
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(actual / name, target)
    corpus = source / "knowledge/data"
    corpus.mkdir(parents=True)
    (corpus / "synthetic.txt").write_text("Test knowledge", encoding="utf-8")
    task = _make_synthetic_task(source / "benchmark/tasks")
    task_dir = source / "benchmark/tasks/test-work"
    task.rename(task_dir)

    monkeypatch.setattr(compare, "files", lambda _: source)
    monkeypatch.setattr(compare, "task_resources", lambda _: task_dir)
    monkeypatch.setattr(registry, "task_resources", lambda _: task_dir)

    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "tasks": ["test-work"], "rounds": 1, "max_minutes": 5,
        "evaluation_timeout_seconds": 15, "final_reserve_seconds": 15,
        "job_max_minutes": 10, "task_arguments": {"test-work": ""},
        "model": "synthetic-model", "effort": "high", "environment_id": "test-environment",
        "python": sys.executable,
        "policy": {
            "metrics": ["speedup"],
            "tolerances": {"speedup": 0.0, "wall_seconds": 0.0, "tokens": 0.0},
            "minimum_pairs": 1,
        },
    }), encoding="utf-8")
    cand_file = tmp_path / "cand_analysis.json"
    cand_file.write_text(json.dumps(CANDIDATE_POLICY.receipt()), encoding="utf-8")

    # Flag exclusivity: analysis flags rejected under --focus knowledge.
    with pytest.raises(SystemExit) as exc_bad_focus:
        main([
            "benchmarks", "compare",
            "--focus", "knowledge",
            "--config", str(config),
            "--candidate-analysis-policy-file", str(cand_file),
            "--output", str(tmp_path / "bad-focus"),
        ])
    assert exc_bad_focus.value.code == 2
    assert "require --focus analyzer" in capsys.readouterr().err

    # Valid analyzer_evolution_report overhead attached to --focus analyzer.
    evo_report = tmp_path / "evo_report.json"
    evo_report.write_text(json.dumps({
        "schema_version": 1,
        "kind": "analyzer_evolution_report",
        "evolver_mode": "deterministic",
        "status": "accepted_h1",
        "rounds_attempted": 2,
        "h0_receipt": DEFAULT_ANALYSIS_POLICY.receipt(),
        "selected_rule": CANDIDATE_POLICY.receipt(),
        "budget": {
            "evolver_calls_submitted": 2,
            "spent_units": 2.0,
            "reserved_units": 0.0,
            "usage_tokens_known": True,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
        },
    }), encoding="utf-8")

    root = tmp_path / "analyzer-compare"
    rc = main([
        "benchmarks", "compare",
        "--focus", "analyzer",
        "--config", str(config),
        "--baseline-analysis-policy", "default",
        "--candidate-analysis-policy-file", str(cand_file),
        "--evolution-report", str(evo_report),
        "--output", str(root),
    ])
    assert rc == 0
    initial = json.loads(capsys.readouterr().out)
    assert initial["focus"] == "analyzer"
    plan = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    assert plan["analysis_policies"]["candidate"]["receipt"] == CANDIDATE_POLICY.receipt()
    assert plan["analysis_policies"]["baseline"]["receipt"] == DEFAULT_ANALYSIS_POLICY.receipt()
    assert plan["evolution_overhead"]["evolver_mode"] == "deterministic"

    # Dispatch candidate trial and verify prompt includes --analysis-policy-file.
    cand_trial = next(t for t in plan["trials"] if t["condition"] == "candidate")
    rc = main([
        "benchmarks", "compare", "--output", str(root),
        "--action", "dispatch", "--trial", cand_trial["id"],
    ])
    assert rc == 0
    dispatched = json.loads(capsys.readouterr().out)
    prompt = dispatched["handoff"]["prompt"]
    assert "--analysis-policy-file" in prompt
    assert "analysis_policy.json" in prompt

    # Tampering analysis_policy.json in trial workspace marks comparison read-only
    # with changed_analysis_policy and blocks mutating operations (e.g. dispatch).
    ws_policy = root / cand_trial["workspace"] / "analysis_policy.json"
    ws_policy.write_text(ws_policy.read_text(encoding="utf-8") + " ", encoding="utf-8")
    assert main(["benchmarks", "compare", "--output", str(root), "--action", "status"]) == 0
    tamper_status = json.loads(capsys.readouterr().out)
    assert tamper_status["read_only"] is True
    assert tamper_status["runtime_issues"][cand_trial["id"]] == "changed_analysis_policy"
    base_trial = next(t for t in plan["trials"] if t["condition"] == "baseline")
    with pytest.raises(SystemExit) as exc_tamper:
        main([
            "benchmarks", "compare", "--output", str(root),
            "--action", "dispatch", "--trial", base_trial["id"],
        ])
    assert exc_tamper.value.code == 2
    assert "Frozen comparison runtime changed" in capsys.readouterr().err
