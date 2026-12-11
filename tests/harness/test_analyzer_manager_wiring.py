"""Tests for P2-S3 (#1065 Slice 3): Manager AnalysisPolicy freeze/resume & compare wiring."""

from __future__ import annotations

import json
import re
import shutil
import sys
import time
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
from inferrsi.harness.records import service_io
from inferrsi.knowledge.atomic.ranking_policy import managed_ranking_policy
from tests.fixtures.service_reuse import call
from tests.fixtures.service_reuse import campaign as campaign

REPO_ROOT = Path(__file__).resolve().parents[2]
DEV02_DIR = REPO_ROOT / "tests/fixtures/analyzer/cases/dev02-confirmed-regression"
DEV_SUITE = REPO_ROOT / "tests/fixtures/analyzer/development.json"

CANDIDATE_POLICY = AnalysisPolicy("p2-reg-boost", {"paired_confirmed_regression": 1.0})


def _make_synthetic_task(tmp_path: Path, *, settings_return: dict | None = None) -> Path:
    task = tmp_path / "task"
    task.mkdir(parents=True)
    (task / "task.json").write_text(json.dumps({"devices": 1}), encoding="utf-8")
    (task / "TASK.md").write_text("Synthetic benchmark task", encoding="utf-8")
    (task / "baseline.py").write_text("FACTOR = 1\n", encoding="utf-8")
    settings_literal = repr(settings_return or {})
    (task / "optimization.py").write_text(
        "import json\n"
        "def validate_arguments(arguments):\n    assert not arguments\n"
        f"    return {settings_literal}\n"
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


def test_profile_compare_service_campaign_mismatch_and_ordinary_protocol_id_setting(
    campaign, tmp_path
):
    dev_suite = json.loads(DEV_SUITE.read_text(encoding="utf-8"))
    dev02 = next(c for c in dev_suite["cases"] if c["id"] == "dev02-confirmed-regression")
    bindings_sha = dev02["bindings_sha256"]

    def _copy_dev02_evidence(target_root: Path) -> Path:
        shutil.copytree(DEV02_DIR / "profile-evidence", target_root / "profile-evidence")
        manifest_dest = target_root / dev02["manifest"]
        if not manifest_dest.exists():
            shutil.copyfile(DEV02_DIR / dev02["manifest"], manifest_dest)
        return manifest_dest

    # 1. Schema-5 service campaign: matching plan.json & campaign.json ranks kv-sync #1.
    root = campaign["root"]
    capsys = campaign["capsys"]
    policy_file = tmp_path / "cand_service_analysis.json"
    policy_file.write_text(json.dumps(CANDIDATE_POLICY.receipt()), encoding="utf-8")
    campaign["start"].extend(["--analysis-policy-file", str(policy_file)])
    call(campaign, "start")
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    assert plan["schema_version"] == service_io.ATTEMPT_PLAN_SCHEMA
    assert service_io.is_service_record(plan) is True
    svc_manifest = _copy_dev02_evidence(root)

    assert main([
        "profile", "compare",
        "--directory", str(root),
        "--manifest", str(svc_manifest),
        "--bindings-sha256", bindings_sha,
        "--analysis-report",
    ]) == 0
    matched_out = json.loads(capsys.readouterr().out)
    assert matched_out["analysis_report"]["status"] == "available"
    assert matched_out["analysis_report"]["hotspots"][0]["scope"] == "kv-sync"

    # Change ONLY plan.json to a valid named H0 while campaign.json retains candidate H1:
    # both records are individually valid, yet Manager and default profile compare must reject.
    plan_h0 = dict(plan)
    plan_h0["analysis_policy"] = DEFAULT_ANALYSIS_POLICY.configuration()
    plan_h0.pop("analysis_policy_source", None)
    (root / "plan.json").write_text(json.dumps(plan_h0), encoding="utf-8")

    with pytest.raises(SystemExit) as exc_status:
        call(campaign, "status")
    assert exc_status.value.code == 2
    assert "Frozen analysis policy differs" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc_replay:
        main([
            "profile", "compare",
            "--directory", str(root),
            "--manifest", str(svc_manifest),
            "--bindings-sha256", bindings_sha,
            "--analysis-report",
        ])
    assert exc_replay.value.code == 2
    assert "Frozen analysis policy differs between campaign records" in capsys.readouterr().err

    # Explicit counterfactual replay still works even when the frozen records disagree.
    assert main([
        "profile", "compare",
        "--directory", str(root),
        "--manifest", str(svc_manifest),
        "--bindings-sha256", bindings_sha,
        "--analysis-report",
        "--analysis-policy", "default",
    ]) == 0
    override_out = json.loads(capsys.readouterr().out)
    assert override_out["analysis_report"]["hotspots"][0]["scope"] == "attn"

    # Removing plan.json while campaign.json still declares H1 must reject default replay
    # instead of silently falling back to H0, while explicit counterfactual replay stays usable.
    (root / "plan.json").unlink()
    with pytest.raises(SystemExit) as exc_missing_plan:
        main([
            "profile", "compare",
            "--directory", str(root),
            "--manifest", str(svc_manifest),
            "--bindings-sha256", bindings_sha,
            "--analysis-report",
        ])
    assert exc_missing_plan.value.code == 2
    assert "plan.json is missing" in capsys.readouterr().err

    assert main([
        "profile", "compare",
        "--directory", str(root),
        "--manifest", str(svc_manifest),
        "--bindings-sha256", bindings_sha,
        "--analysis-report",
        "--analysis-policy", "default",
    ]) == 0
    missing_plan_override = json.loads(capsys.readouterr().out)
    assert missing_plan_override["analysis_report"]["hotspots"][0]["scope"] == "attn"

    # 2. Ordinary schema-2 benchmark session whose task settings contain protocol_id:
    #    must not be misclassified as service_reuse (its ordinary receipt keeps config_sha256).
    ord_task = _make_synthetic_task(
        tmp_path / "ord-proto-task", settings_return={"protocol_id": "custom-ordinary-proto"}
    )
    ord_sess = tmp_path / "ord-proto-sess"
    _run_ordinary(
        StartBenchmarkSession(
            session=ord_sess,
            task="synthetic-proto",
            evaluation_args="",
            rounds=1,
            max_minutes=5,
            evaluation_timeout_seconds=15,
            final_reserve_seconds=15,
            condition="cand-ordinary",
            analysis_policy=CANDIDATE_POLICY.receipt(),
        ),
        task_source=ord_task,
    )
    ord_plan = json.loads((ord_sess / "plan.json").read_text(encoding="utf-8"))
    assert ord_plan["schema_version"] == 2
    assert ord_plan["evaluation_settings"]["protocol_id"] == "custom-ordinary-proto"
    assert service_io.is_service_record(ord_plan) is False
    assert _run_ordinary(SessionStatus(session=ord_sess))["state"] == "active"

    ord_manifest = _copy_dev02_evidence(ord_sess)
    assert main([
        "profile", "compare",
        "--directory", str(ord_sess),
        "--manifest", str(ord_manifest),
        "--bindings-sha256", bindings_sha,
        "--analysis-report",
    ]) == 0
    ord_out = json.loads(capsys.readouterr().out)
    assert ord_out["analysis_report"]["status"] == "available"
    assert ord_out["analysis_report"]["hotspots"][0]["scope"] == "kv-sync"
    assert ord_out["analysis_report"]["conditions"]["analysis_policy"] == CANDIDATE_POLICY.receipt()


def test_benchmarks_compare_focus_analyzer_report_writes_json_markdown_and_html(
    tmp_path, monkeypatch, capsys
):
    source = tmp_path / "source-report/inferrsi"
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

    root = tmp_path / "analyzer-compare-report"
    assert main([
        "benchmarks", "compare",
        "--focus", "analyzer",
        "--config", str(config),
        "--baseline-analysis-policy", "default",
        "--candidate-analysis-policy-file", str(cand_file),
        "--evolution-report", str(evo_report),
        "--output", str(root),
    ]) == 0
    initial = json.loads(capsys.readouterr().out)

    def _op(action, trial=None, *extra):
        argv = ["benchmarks", "compare", "--output", str(root), "--action", action]
        if trial:
            argv += ["--trial", trial]
        assert main([*argv, *extra]) == 0
        return json.loads(capsys.readouterr().out)

    def _complete_trial(trial_id: str, factor: float):
        opened = time.time()
        dispatched = _op("dispatch", trial_id)
        prompt = dispatched["handoff"]["prompt"]
        command = json.loads(re.search(r"Start argv .*?: (\[.*\])\n", prompt).group(1))
        sid = f"sess-{trial_id}"
        receipt = root / f"{sid}-receipt.json"
        receipt.write_text('{"synthetic_host_creation":true}', encoding="utf-8")
        _op("bind", trial_id, "--host", "synthetic", "--session-id", sid, "--receipt", str(receipt))

        assert main(list(command[4:])) == 0
        campaign_dir = Path(json.loads(capsys.readouterr().out)["session"])
        evidence = campaign_dir.parent / "baseline-profile.txt"
        evidence.write_text("Synthetic bottleneck profile.", encoding="utf-8")
        assert main([
            "session", "diagnose", "--session", str(campaign_dir),
            "--bottleneck", "kv-sync", "--evidence", str(evidence),
        ]) == 0
        capsys.readouterr()

        cand_code = campaign_dir.parent / "candidate.py"
        cand_code.write_text(f"FACTOR = {factor}\n", encoding="utf-8")
        assert main([
            "session", "round", "--session", str(campaign_dir),
            "--candidate", str(cand_code), "--strategy", "optimize",
            "--hypothesis", "Optimize kv-sync",
        ]) == 0
        capsys.readouterr()
        assert main(["session", "final", "--session", str(campaign_dir)]) == 0
        capsys.readouterr()

        obs = root / f"{sid}-observation.json"
        obs.write_text(json.dumps({
            "host": "synthetic",
            "session_id": sid,
            "state": "completed",
            "native_receipt": {"synthetic": True},
            "benchmark_observation": {
                "model": "synthetic-model",
                "effort": "high",
                "environment_id": "test-environment",
                "environment_fingerprint": "a" * 64,
                "knowledge_policy_violation": False,
            },
            "usage_scope": "session_total",
            "usage": {"input_tokens": 500, "output_tokens": 100, "cached_input_tokens": 0},
            "native_session_window": {
                "session_id": sid,
                "started_at": opened,
                "ended_at": time.time() + 1.0,
            },
        }), encoding="utf-8")
        _op("record", trial_id, "--observation", str(obs))
        return _op("collect", trial_id)

    cand_trial = next(t for t in initial["trials"] if t["condition"] == "candidate")
    base_trial = next(t for t in initial["trials"] if t["condition"] == "baseline")
    assert _complete_trial(cand_trial["id"], factor=3.0)["trial"]["eligible"] is True
    assert _complete_trial(base_trial["id"], factor=1.5)["trial"]["eligible"] is True

    rep = _op("report")
    assert rep["assessment"]["conclusion"]["kind"] == "efficiency_improved"
    assert "Candidate analysis policy" in rep["assessment"]["conclusion"]["text"]
    speedup = rep["assessment"]["tasks"][0]["metrics"]["speedup"]
    assert speedup["candidate_median"] == pytest.approx(3.0)
    assert speedup["baseline_median"] == pytest.approx(1.5)
    assert speedup["paired_factor"] == pytest.approx(2.0)

    json_report = json.loads(Path(rep["reports"]["json"]).read_text(encoding="utf-8"))
    md_report = Path(rep["reports"]["markdown"]).read_text(encoding="utf-8")
    html_report = Path(rep["reports"]["html"]).read_text(encoding="utf-8")

    assert json_report["focus"] == "analyzer"
    assert json_report["benchmark_metrics"]["treatment"] == "candidate"
    assert json_report["benchmark_metrics"]["reference"] == "baseline"
    assert json_report["analysis_policies"]["candidate"]["receipt"] == CANDIDATE_POLICY.receipt()
    assert (
        json_report["analysis_policies"]["baseline"]["receipt"]
        == DEFAULT_ANALYSIS_POLICY.receipt()
    )
    assert json_report["evolution_overhead"]["evolver_mode"] == "deterministic"
    assert json_report["evolution_overhead"]["budget"]["spent_units"] == 2.0

    for doc in (md_report, html_report):
        assert "Analyzer policy comparison" in doc
        assert "Candidate median" in doc
        assert "Baseline median" in doc
        assert "Analyzer policy receipts" in doc
        assert "p2-reg-boost" in doc
        assert CANDIDATE_POLICY.receipt()["config_sha256"] in doc
        assert DEFAULT_ANALYSIS_POLICY.receipt()["config_sha256"] in doc
        assert "Evolver search overhead" in doc
        assert "Token consumption below 1 favors candidate" in doc
        assert "favors the candidate analysis policy" in doc
    assert "<h1>Analyzer policy comparison</h1>" in html_report
