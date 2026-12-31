"""Delivery acceptance fixtures use synthetic measurements, never a performance claim."""

import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
from zipfile import ZipFile

import pytest

from inferrsi.apps import delivery
from inferrsi.apps.cli import main
from inferrsi.apps.delivery.projection import metric
from inferrsi.apps.delivery.render import reports
from inferrsi.apps.delivery.schema import decode, empty_result, validate_result
from inferrsi.apps.delivery.snapshot import MAX_DOCUMENT_BYTES, Snapshot, SnapshotChanged
from inferrsi.apps.storage import archive
from inferrsi.apps.storage.artifacts import atomic_write_json, sha256
from inferrsi.apps.storage.result import preparation_result
from inferrsi.apps.views.dashboard import dashboard_snapshot
from inferrsi.harness import manager
from inferrsi.harness.manager import _state as optimization
from inferrsi.harness.manager import inspect_session_status
from inferrsi.harness.records.service_io import ATTEMPT_PLAN_SCHEMA
from tests.fixtures.diagnosis import diagnosis_evidence
from tests.harness.test_sequential_project import _short_check
from tests.harness.test_sequential_project import one_shot as one_shot


def make_campaign(tmp_path, *, scores=(5,), final=True, final_verdict="PASS", usage=False,
                  benchmark=False, execution_state="completed", returncode=0, metrics_policy=None):
    root = tmp_path / "campaign"
    frozen = root / "frozen"
    frozen.mkdir(parents=True)
    (frozen / "baseline.py").write_text("10", encoding="utf-8")
    (frozen / "TASK.md").write_text("Synthetic test; no accelerator claim", encoding="utf-8")
    plan = {
        "schema_version": 2,
        "task": "synthetic",
        "task_source": "project",
        "condition": "test",
        "candidate_kind": "file",
        "candidate_name": "candidate.py",
        "baseline_path": "frozen/baseline.py",
        "working_candidate": "candidate.py",
        "round_mode": "exact",
        "round_limit": len(scores),
        "max_seconds": 600,
        "final_reserve_seconds": 60,
        "selection": {"direction": "minimize", "metric": "latency", "initial_score": 10},
        "evaluation_settings": {
            "metric_key": "latency",
            "metric_unit": "ms",
            "scope": "synthetic",
            "direction": "minimize",
            "repetitions": 2,
        },
        "frozen_files": {p.name: sha256(p) for p in frozen.iterdir()},
    }
    if benchmark:
        from inferrsi.benchmark.summary import POLICY

        plan.update(task_source="benchmark", report_metadata={
            "benchmark_metrics": POLICY if metrics_policy is None else metrics_policy})
    optimization.initialize(root, plan)
    optimization.record_diagnosis(root, "Reference operation", diagnosis_evidence(root))

    def execute(root, directory, plan, deadline):
        (directory / "execution").mkdir()
        execution = {"status": execution_state, "returncode": returncode, "elapsed_seconds": 1}
        atomic_write_json(directory / "execution/execution.json", execution)
        value = float((directory / "candidate.py").read_text())
        atomic_write_json(directory / "measurement.json", {"synthetic_value": value})
        return execution

    def assess(root, directory, plan, execution):
        value = json.loads((directory / "measurement.json").read_text())["synthetic_value"]
        verdict = final_verdict if "final" in directory.parts else "PASS"
        if value >= 10:
            verdict = "FAIL"
        return {
            "status": "completed",
            "score": value,
            "baseline_score": 10,
            "verdict": verdict,
            "eligible": verdict == "PASS",
            "quality_passed": True,
            "speedup": 10 / value,
            "scope": "synthetic",
            "claim_id": "synthetic-primary",
            "reason": "Synthetic fixture assessment",
            "metrics": {
                "name": "latency",
                "unit": "ms",
                "direction": "minimize",
                "baseline": 10,
                "candidate": value,
                "samples": {"baseline": [10, 10], "candidate": [value, value]},
            },
            "evidence_files": {"measurement.json": sha256(directory / "measurement.json")},
        }

    for index, score in enumerate(scores):
        candidate = root / "candidate.py"
        candidate.write_text(str(score), encoding="utf-8")
        usage_path = None
        if usage and index == 0:
            usage_path = root / "tokens.json"
            atomic_write_json(
                usage_path, {"input_tokens": 100, "output_tokens": 20, "cached_input_tokens": 50}
            )
        optimization.evaluate_round(
            root,
            candidate=candidate,
            hypothesis=f"Synthetic score {score}",
            usage=usage_path,
            execute=execute,
            assess=assess,
        )
    if final:
        usage_path = root / "session-tokens.json" if usage else None
        if usage_path:
            atomic_write_json(usage_path, {"input_tokens": 1000, "output_tokens": 200})
        optimization.evaluate_round(
            root,
            candidate=None,
            hypothesis="Independent final",
            usage=usage_path,
            execute=execute,
            assess=assess,
            final=True,
        )
    return root


def export(root, tmp_path, name="delivery"):
    output = tmp_path / name
    receipt = delivery.export_bundle(root, output, export_id=name)
    assert receipt["status"] == "published", receipt
    return delivery.read_bundle(output), output


def state(root):
    return json.loads((root / "state.json").read_text())


def rewrite_final(root, value):
    final = value["final"]
    path = root / final["path"] / "observation.json"
    atomic_write_json(
        path, {key: item for key, item in final.items() if key != "observation_sha256"}
    )
    final["observation_sha256"] = sha256(path)
    atomic_write_json(root / "state.json", value)


def test_complete_bundle_agrees_across_views_and_preserves_sources(tmp_path):
    root = make_campaign(tmp_path)
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    result, output = export(root, tmp_path)
    assert result["completion"]["status"] == "completed"
    assert result["outcome"]["kind"] == "improved"
    assert result["acceptance"]["verdict"] == "PASS"
    assert result["acceptance"]["delivery_accepted"] is True
    assert result["final"]["binding"] == {"verified": True, "kind": "fingerprint"}
    assert len(result["rounds"]) == 1
    final_metric = next(m for m in result["metrics"] if m["phase"] == "final")
    assert (
        final_metric["baseline"],
        final_metric["candidate"],
        final_metric["speedup"],
        final_metric["improvement_pct"],
    ) == (10, 5, 2, 50)
    fingerprint = sha256(output / "campaign-result.json")
    for filename in ("report.md", "report.html"):
        text = (output / filename).read_text()
        assert fingerprint in text and "improved" in text and "PASS" in text
        assert "latency" in text and "ms" in text
    assert {p.name for p in output.iterdir()} == {
        "report.md",
        "report.html",
        "campaign-result.json",
        "artifacts.json",
    }
    assert all((root / name).read_bytes() == raw for name, raw in before.items())
    second, _ = export(root, tmp_path, "second")
    assert second["metrics"] == result["metrics"]
    assert second["outcome"] == result["outcome"]


def test_frozen_and_attempt_scoped_delivery_keep_the_v1_compatibility_field(tmp_path):
    from inferrsi.knowledge.ranking_policy import managed_ranking_policy

    sample = "service-blocked-no-pending"
    archive_path = (Path(__file__).resolve().parents[1] / "fixtures"
                    / "optimization-session" / "rfc-766-freeze" / "samples.zip")
    with ZipFile(archive_path) as archive:
        archive.extractall(tmp_path, [name for name in archive.namelist()
                                      if name.startswith(sample + "/")])
    root = tmp_path / sample
    plan_path, campaign_path = root / "plan.json", root / "campaign.json"
    old_plan, old_campaign = plan_path.read_bytes(), campaign_path.read_bytes()
    historical, _ = export(root, tmp_path, "historical")
    assert historical["execution"]["evaluation_mode"] == "service_reuse"
    assert "service_lifetime" not in historical["execution"]
    assert plan_path.read_bytes() == old_plan and campaign_path.read_bytes() == old_campaign

    plan, campaign = json.loads(old_plan), json.loads(old_campaign)
    del plan["evaluation_mode"]
    atomic_write_json(plan_path, plan)
    with pytest.raises(ValueError, match="Incompatible service campaign records"):
        delivery.project(root, export_id="missing-legacy-marker")

    del campaign["evaluation_mode"]
    plan["schema_version"] = ATTEMPT_PLAN_SCHEMA
    policy = {"comparison": {"protocol": "reference_then_candidate"},
              "service_lifetime": {"scope": "attempt"}}
    guard = {"max_rounds_without_refresh": 1}
    plan["evaluation_settings"]["reference_guard"] = guard
    atomic_write_json(root / "frozen/evaluation.json", plan["evaluation_settings"])
    ranking = managed_ranking_policy("applicability").configuration()
    for name, fields, error in (
        ("missing-guard", {}, "Incompatible frozen service execution policy"),
        ("boolean-guard", {"reference_guard": {"max_rounds_without_refresh": True}},
         "max_rounds_without_refresh must be a positive integer"),
    ):
        for path, record in ((plan_path, plan), (campaign_path, campaign)):
            record.update(
                policy, comparison={**policy["comparison"], **fields}, ranking_policy=ranking,
            )
            atomic_write_json(path, record)
        output = tmp_path / name
        with pytest.raises(ValueError, match=error):
            delivery.project(root, export_id=output.name)
        receipt = delivery.export_bundle(root, output, export_id=output.name)
        assert receipt["status"] == "error" and not output.exists()

    policy["comparison"]["reference_guard"] = guard
    for path, record in ((plan_path, plan), (campaign_path, campaign)):
        record.update(policy)
        atomic_write_json(path, record)
    new, _ = export(root, tmp_path, "attempt-scoped")
    assert new["execution"] == {**historical["execution"], **policy}
    projected_guard = new["execution"]["comparison"]["reference_guard"]
    assert type(projected_guard["max_rounds_without_refresh"]) is int
    assert "evaluation_mode" not in json.loads(plan_path.read_bytes())
    assert "evaluation_mode" not in json.loads(campaign_path.read_bytes())

    campaign["service_lifetime"] = {"scope": "task_protocol"}
    atomic_write_json(campaign_path, campaign)
    with pytest.raises(ValueError, match="Incompatible service campaign records"):
        delivery.project(root, export_id="conflicting-service-lifetime")


@pytest.mark.parametrize(("execution", "identity_column", "identity_key"), [
    ({"comparison": {"protocol": "reference_then_candidate"},
      "service_lifetime": {"scope": "attempt"}}, "Revision", "revision"),
    ({"evaluation_mode": "service_reuse"}, "Revision", "revision"),
    ({"evaluation_mode": "abba"}, "Fingerprint", "candidate_fingerprint"),
])
def test_reports_preserve_independent_final_identity(execution, identity_column, identity_key):
    result = empty_result("delivery", 0, "fixture")
    result["execution"].update(execution)
    final = {"attempt_id": "final1", "candidate_id": "best", identity_key: "identity1",
             "verdict": "PASS", "assessment_provenance": None, "current": True}
    if identity_key == "revision":
        result["execution"]["stage_id"] = "formal"
        final.update(stage_id="formal", reference_epoch=2, protocol_ref="source:protocol")
    result["final_attempts"] = [final]
    markdown, html = (report.decode("utf-8") for report in reports(result, "resultdigest"))
    for report in (markdown, html):
        assert "Independent final attempts" in report
        assert "identity1" in report
    assert f"| Attempt | Candidate | {identity_column} |" in markdown
    assert f"<th>Attempt</th><th>Candidate</th><th>{identity_column}</th>" in html
    if identity_key == "revision":
        assert "| Stage | Epoch | Protocol |" in markdown
        assert "<th>Stage</th><th>Epoch</th><th>Protocol</th>" in html


def test_frozen_schema_two_is_readable_without_comparison_policy(tmp_path):
    sample = "ordinary-pending"
    archive_path = (Path(__file__).resolve().parents[1] / "fixtures"
                    / "optimization-session" / "rfc-766-freeze" / "samples.zip")
    with ZipFile(archive_path) as archive:
        archive.extractall(tmp_path, [name for name in archive.namelist()
                                      if name.startswith(sample + "/")])
    root = tmp_path / sample
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    plan = json.loads(before[Path("plan.json")])
    assert plan["schema_version"] == 2 and "comparison" not in plan

    status = inspect_session_status(root)
    assert status["read_only"] and status["pending"]["kind"] == "round"
    assert "comparison" not in dashboard_snapshot(root)["data"]
    report, _ = export(root, tmp_path)
    assert "comparison" not in report["execution"]
    assert report["rounds"][0]["execution_state"] == "pending"
    assert {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("final,verdict", [(False, "PASS"), (True, "FAIL"), (True, "INCONCLUSIVE")])
def test_search_pass_is_never_substituted_for_missing_or_failed_final(tmp_path, final, verdict):
    root = make_campaign(tmp_path, final=final, final_verdict=verdict)
    result, _ = export(root, tmp_path)
    assert result["rounds"][0]["verdict"] == "PASS"
    assert result["outcome"]["kind"] == "undetermined"
    assert result["acceptance"]["delivery_accepted"] is False
    assert result["acceptance"]["verdict"] == (verdict if final else None)
    assert result["final"] is not None if final else result["final"] is None
    assert result["completion"]["status"] == ("completed" if final else "incomplete")


@pytest.mark.parametrize("final", [False, True])
def test_baseline_gain_only_after_completed_final(tmp_path, final):
    root = make_campaign(tmp_path, scores=(10,), final=final)
    result, _ = export(root, tmp_path)
    assert result["outcome"]["kind"] == "baseline_retained"
    assert result["outcome"]["optimization_speedup"] == (1 if final else None)
    assert result["acceptance"]["verdict"] == ("FAIL" if final else None)


@pytest.mark.parametrize(
    "damage",
    [
        "missing_measurement",
        "changed_measurement",
        "missing_assessment",
        "invalid_assessment",
        "changed_candidate",
        "changed_final",
    ],
)
def test_damaged_evidence_does_not_rewrite_history_or_accept_different_code(tmp_path, damage):
    root = make_campaign(tmp_path)
    value = state(root)
    directory = root / value["final"]["path"]
    if damage == "missing_measurement":
        (directory / "measurement.json").unlink()
    elif damage == "changed_measurement":
        (directory / "measurement.json").write_text('{"synthetic_value": 1}')
    elif damage == "missing_assessment":
        (directory / "observation.json").unlink()
    elif damage == "invalid_assessment":
        (directory / "observation.json").write_text('{"assessment": "PASS"')
    elif damage == "changed_candidate":
        (root / value["best"]["path"]).write_text("1000")
    else:
        (directory / "candidate.py").write_text("1000")
    result, output = export(root, tmp_path)
    assert result["acceptance"]["delivery_accepted"] is False
    assert result["outcome"]["kind"] == "undetermined"
    assert result["acceptance"]["verdict"] == "PASS"
    assert result["completion"]["status"] == "completed"
    assert "Current gaps" in (output / "report.md").read_text()
    with pytest.raises((ValueError, FileNotFoundError)):
        optimization.read_session_records(root)  # Normal execution reader remains strict.


@pytest.mark.parametrize("verdict", ["PASS", "FAIL", "INCONCLUSIVE"])
@pytest.mark.parametrize("damage", ["missing", "invalid", "changed"])
def test_cached_final_preserves_history_without_verifying_delivery(tmp_path, verdict, damage):
    root = make_campaign(tmp_path, final_verdict=verdict)
    committed = (root / "state.json").read_bytes()
    record = state(root)["final"]
    observation = root / record["path"] / "observation.json"
    if damage == "missing":
        observation.unlink()
    elif damage == "invalid":
        observation.write_text('{"assessment":')
    else:
        changed = json.loads(observation.read_text())
        changed["assessment"]["verdict"] = "FAIL" if verdict == "PASS" else "PASS"
        atomic_write_json(observation, changed)
    result, output = export(root, tmp_path)
    assert (root / "state.json").read_bytes() == committed
    assert result["completion"]["status"] == "completed"
    assert result["acceptance"]["status"] == "assessed"
    assert result["acceptance"]["verdict"] == verdict
    assert result["acceptance"]["delivery_accepted"] is False
    assert result["outcome"]["kind"] == "undetermined"
    assert result["outcome"]["optimization_speedup"] is None
    provenance = {
        "kind": "cached_state",
        "artifact_ref": "source:state.json",
        "json_pointer": "/final/assessment",
        "verification": "unverified",
    }
    assert result["acceptance"]["assessment_ref"] == "source:state.json"
    assert result["acceptance"]["assessment_provenance"] == provenance
    assert result["final"]["assessment_provenance"] == provenance
    check = next(c for c in result["checks"] if c["phase"] == "final")
    assert check["observation"] == record["assessment"]
    assert check["assessment_provenance"] == provenance
    assert "source:state.json" in check["evidence_refs"]
    assert "source:" + record["path"] + "/observation.json" in check["evidence_refs"]
    assert not [m for m in result["metrics"] if m["phase"] == "final"]
    for filename in ("report.md", "report.html"):
        text = (output / filename).read_text()
        assert "cached state; unverified" in text
        assert "Current gaps" in text


def test_conflicting_retained_observation_cannot_verify_cached_pass(tmp_path):
    root = make_campaign(tmp_path)
    value = state(root)
    record = value["final"]
    observation = root / record["path"] / "observation.json"
    changed = json.loads(observation.read_text())
    changed["assessment"]["verdict"] = "FAIL"
    atomic_write_json(observation, changed)
    record["observation_sha256"] = sha256(observation)
    atomic_write_json(root / "state.json", value)
    result, _ = export(root, tmp_path)
    assert result["acceptance"]["verdict"] == "PASS"
    assert result["acceptance"]["assessment_provenance"]["kind"] == "cached_state"
    assert result["acceptance"]["delivery_accepted"] is False
    assert any(g["code"] == "ASSESSMENT_CONFLICT" for g in result["gaps"])
    result["acceptance"]["delivery_accepted"] = True
    with pytest.raises(ValueError, match="Delivery acceptance requires"):
        validate_result(result)


def _refresh_after_blocked_final(c, *, later=None, retry=False):
    guard = {"max_age_seconds": 120, "short_check": _short_check()}
    c.start(guard, rounds=3 if later else 1, round_mode="up_to" if later else "exact")
    c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("B", 12)
    c.offset.write_text("2")
    valid = '{"status":"completed","metric":12,"unit":"ms"}'
    c.guard_metric.write_text(valid)
    blocked = c.run(manager.FinalizeSession, reason="Confirm B")
    assert blocked["reference_block_reason"] == "reference_drift_exceeded"
    options = {"drift": True, "reason": "Remeasure A and B"}
    if retry:
        c.guard_metric.write_text(valid.replace("ms", "unknown"))
        failed = c.run(manager.RefreshSessionReferences, **options)
        assert failed["state"] == "blocked"
        options["retry_of"] = failed["latest_observation"]["attempt_id"]
        c.guard_metric.write_text(valid)
    assert c.run(manager.RefreshSessionReferences, **options)["can_finalize"]
    if later:
        c.diagnose()
        c.submit("C", later)


@pytest.mark.parametrize("later, below_gate, retry, speedup", [
    (None, False, False, 14 / 12),
    (None, True, False, None),
    (None, False, True, 14 / 12),
    (11, False, True, 14 / 12),
    (11, False, False, 14 / 12),  # C rejected, B still competes against refreshed A
    (15, False, False, 17 / 12),  # C adopted, B is its explicit acceptance parent
])
def test_delivery_after_final_reference_refresh(
    one_shot, capsys, tmp_path, later, below_gate, retry, speedup,
):
    c = one_shot
    _refresh_after_blocked_final(c, later=later, retry=retry)
    if below_gate:
        c.offset.write_text("0.05")  # 12.05 does not clear the 1% improvement gate.
    command = ["session", "final", "--session", str(c.root), "--reason", "Confirm"]
    if retry:
        valid = c.guard_metric.read_text()
        c.guard_metric.write_text(valid.replace("ms", "unknown"))
        failed = c.run(manager.FinalizeSession, reason="Check updated reference")
        assert failed["reference_block_reason"] == "reference_check_unavailable"
        c.guard_metric.write_text(valid)
        command.extend(["--retry-of", failed["final"]["attempt_id"]])
    assert main(command) == 0
    receipt = json.loads(capsys.readouterr().out)["delivery"]
    assert receipt["status"] == "published"
    auto = delivery.read_bundle(c.root / "delivery" / receipt["export_id"])
    output = tmp_path / "standalone"
    original = (c.root / "state.json").read_bytes()
    assert main(["export", "--input", str(c.root), "--output", str(output)]) == 0
    assert (c.root / "state.json").read_bytes() == original
    _, committed, summary = manager.read_session_records(c.root)
    assert committed["final"]["parent"]["score"] == (14 if later == 15 else 12)
    assert committed["final"]["assessment"]["baseline_score"] == 12
    assert summary["optimization_speedup"] == speedup
    for result in (auto, delivery.read_bundle(output)):
        assert result["acceptance"]["verdict"] == ("FAIL" if below_gate else "PASS")
        assert not any(g["code"] == "REFERENCE_EVIDENCE_UNVERIFIED" for g in result["gaps"])
        assert result["acceptance"]["delivery_accepted"] is (not below_gate)
        assert result["outcome"]["optimization_speedup"] == speedup


def _check_refresh_rejected(root, committed):
    (root / "state.json").write_text(json.dumps(committed))
    _, result, _ = delivery.project(root, export_id="check")
    assert not result["acceptance"]["delivery_accepted"]
    assert result["outcome"]["optimization_speedup"] is None
    assert any(g["code"] == "REFERENCE_EVIDENCE_UNVERIFIED" for g in result["gaps"])


def test_refresh_needs_the_verified_winner_before_remeasurement(one_shot):
    c = one_shot
    _refresh_after_blocked_final(c, later=11)
    c.run(manager.FinalizeSession, reason="Confirm after rejecting C")
    committed = state(c.root)
    attempts = committed["attempts"]
    winner, other = attempts[1], attempts[-2]
    # C lost. Only its own history falls back to the cache when its observation is lost.
    (c.root / other["path"] / "observation.json").unlink()
    _, result, _ = delivery.project(c.root, export_id="check")
    assert result["acceptance"]["delivery_accepted"]
    assert result["rounds"][-1]["assessment_provenance"]["kind"] == "cached_state"
    for change in ({"selected": False}, {"selected": 1}, {"reference_epoch": 1},
                   {"candidate_sha256": attempts[0]["candidate_sha256"]}):
        changed = [attempts[0], {**winner, **change}, *attempts[2:]]
        _check_refresh_rejected(c.root, {**committed, "attempts": changed})

    # Even matching the slot and retained observation cannot repair a dangling parent.
    replacement = {**winner, "attempt_id": "different"}
    observation = c.root / winner["path"] / "observation.json"
    observation.write_text(json.dumps({
        k: v for k, v in replacement.items() if k != "observation_sha256"
    }))
    replacement["observation_sha256"] = sha256(observation)
    attempts[1] = replacement
    committed["rounds"][0]["attempt_ids"] = [replacement["attempt_id"]]
    _check_refresh_rejected(c.root, committed)


def test_refresh_and_final_retries_require_their_immediate_predecessors(one_shot):
    c = one_shot
    _refresh_after_blocked_final(c, retry=True)
    valid = c.guard_metric.read_text()
    c.guard_metric.write_text(valid.replace("ms", "unknown"))
    failed = c.run(manager.FinalizeSession)
    c.guard_metric.write_text(valid)
    c.run(manager.FinalizeSession, retry_of=failed["final"]["attempt_id"])
    committed = state(c.root)
    records = committed["attempts"]
    for index in (3, 5):
        target = records[index]
        assert records[index + 1]["retry_of"] == target["attempt_id"]
        missing = records[:index] + records[index + 1:]
        _check_refresh_rejected(c.root, {**committed, "attempts": missing})
        changed = {**target["assessment"], "reason": "reference_drift_exceeded"}
        conflict = [*records[:index], {**target, "assessment": changed}, *records[index + 1:]]
        _check_refresh_rejected(c.root, {**committed, "attempts": conflict})
        # A refresh cannot skip its failed predecessor. The current Final cannot
        # name the drifted Final from the previous epoch, even with new digests.
        retry = {**records[index + 1], "retry_of": records[2]["attempt_id"]}
        path = c.root / retry["path"] / "observation.json"
        original = path.read_bytes()
        path.write_text(json.dumps({k: v for k, v in retry.items() if k != "observation_sha256"}))
        retry["observation_sha256"] = sha256(path)
        changed = [*records[:index + 1], retry, *records[index + 2:]]
        _check_refresh_rejected(c.root, {**committed, "attempts": changed, "final": changed[-1]})
        path.write_bytes(original)


def test_refresh_cannot_export_a_conflicting_winner(one_shot, monkeypatch, capsys, tmp_path):
    c = one_shot
    _refresh_after_blocked_final(c)
    after_final = delivery.after_final

    def conflict(args, result):
        committed = state(c.root)
        committed["attempts"][1]["selected"] = False
        (c.root / "state.json").write_text(json.dumps(committed))
        return after_final(args, result)

    monkeypatch.setattr(delivery, "after_final", conflict)
    assert main(["session", "final", "--session", str(c.root)]) == 0
    receipt = json.loads(capsys.readouterr().out)["delivery"]
    output = tmp_path / "manual"
    assert main(["export", "--input", str(c.root), "--output", str(output)]) == 0
    for target in (c.root / "delivery" / receipt["export_id"], output):
        result = delivery.read_bundle(target)
        assert not result["acceptance"]["delivery_accepted"]
        assert result["outcome"]["optimization_speedup"] is None
        assert any(g["code"] == "REFERENCE_EVIDENCE_UNVERIFIED" for g in result["gaps"])


def test_refresh_binds_the_successful_execution_and_parent_measurement(one_shot):
    c = one_shot
    _refresh_after_blocked_final(c, retry=True)
    c.run(manager.FinalizeSession)
    original = (c.root / "state.json").read_bytes()
    for case in ("stale-receipt", "missing-parent", "wrong-parent", "missing-both",
                 "short-digest", "short-omitted", "undeclared-attachment", "legacy"):
        committed = json.loads(original)
        failed, refresh = committed["attempts"][-3:-1]
        folder = c.root / refresh["path"]
        execution = refresh["execution"]
        assessment = refresh["assessment"]
        parent = assessment["parent_assessment"]["evidence_files"]
        measurement = next(path for path in parent if "/parent-measurement-" in path)
        if case == "stale-receipt":
            execution["execution_receipt"]["attempt_id"] = failed["attempt_id"]
        elif case == "missing-parent":
            del assessment["evidence_files"][measurement]
        elif case == "wrong-parent":
            parent[measurement] = "0" * 64
        elif case == "missing-both":
            del assessment["evidence_files"][measurement], parent[measurement]
        elif case == "short-digest":
            execution["short_check"]["receipt_sha256"] = "0" * 64
        elif case == "short-omitted":
            del execution["short_check"], assessment["reference_guard"]
            execution["execution_receipt"]["steps"].pop(0)
            del assessment["evidence_files"]["execution/short-check/result.json"]
            committed["reference_guard_state"]["short_check_anchor"] = None
        elif case == "undeclared-attachment":
            quality = "execution/parent-quality-candidate/result.json"
            source = folder / quality
            before = source.read_bytes()
            value = {**json.loads(before), "retained_evidence": {"proof.txt": "1" * 64}}
            source.write_text(json.dumps(value))
            parent[quality] = assessment["evidence_files"][quality] = sha256(source)
            for step in execution["execution_receipt"]["steps"]:
                if step["result"]["path"] == quality:
                    step["result"]["sha256"] = sha256(source)
        else:
            del refresh["execution_receipt_version"], execution["execution_receipt"]
        # Keep both cached copies and their digests in sync to isolate the binding.
        path = folder / "execution/execution.json"
        path.write_text(json.dumps(execution))
        refresh["execution_sha256"] = sha256(path)
        obs = folder / "observation.json"
        obs.write_text(json.dumps({k: v for k, v in refresh.items() if k != "observation_sha256"}))
        refresh["observation_sha256"] = sha256(obs)
        if case != "legacy":
            _check_refresh_rejected(c.root, committed)
            if case == "undeclared-attachment":
                source.write_bytes(before)
        else:
            (c.root / "state.json").write_text(json.dumps(committed))
            _, result, _ = delivery.project(c.root, export_id="check")
            assert result["acceptance"]["delivery_accepted"]


def test_refreshed_final_requires_the_qualifying_evidence(one_shot):
    c = one_shot
    _refresh_after_blocked_final(c)
    c.run(manager.FinalizeSession)
    path = c.root / "state.json"
    committed = state(c.root)
    baseline, first, blocked, refresh, final = committed["attempts"]

    def verified():
        _, result, _ = delivery.project(c.root, export_id="check")
        return result["acceptance"]["delivery_accepted"]

    assert verified()
    for record, name in (
        (first, "observation.json"),
        (blocked, "observation.json"), (blocked, "execution/execution.json"),
        (blocked, "candidate"), (refresh, "observation.json"),
        (refresh, "execution/execution.json"), (refresh, "candidate"),
        (refresh, "parent"), (final, "observation.json"),
    ):
        source = c.root / record["path"] / name
        moved = source.rename(source.with_name("removed"))
        assert not verified(), (record["kind"], name)
        moved.rename(source)

    # The qualifying Final must still be present after the last round, with no
    # intervening successful refresh. A cached parent cannot grant eligibility.
    previous = {**refresh, "attempt_id": "another-refresh"}
    for attempts in (
        [baseline, first, refresh, final],
        [baseline, blocked, first, refresh, final],
        [baseline, first, blocked, previous, refresh, final],
    ):
        path.write_text(json.dumps({**committed, "attempts": attempts}))
        assert not verified()
    explicit = {**committed["best"], "parent_reference_at_acceptance":
                committed["initial_reference"]}
    path.write_text(json.dumps({**committed, "best": explicit}))
    assert not verified()
    for field, value in (("kind", "baseline"), ("candidate_id", "A"),
                         ("attempt_id", first["attempt_id"]),
                         ("path", committed["initial_reference"]["path"]),
                         ("sha256", committed["initial_reference"]["sha256"]),
                         ("reference_epoch", 0), ("score", 15)):
        best = {**committed["best"], field: value}
        path.write_text(json.dumps({**committed, "best": best, "comparison_parent": best}))
        assert not verified()

    # Pin the refreshed baseline even when Final and its observation agree with each other.
    path.write_text(json.dumps(committed))
    obs = c.root / final["path"] / "observation.json"
    original = obs.read_bytes()
    for score in (10, None):
        value = {**final["assessment"], "baseline_score": score}
        if score is None:
            del value["baseline_score"]
        changed = {**final, "assessment": value}
        obs.write_text(json.dumps({k: v for k, v in changed.items() if k != "observation_sha256"}))
        changed["observation_sha256"] = sha256(obs)
        _check_refresh_rejected(c.root, {**committed, "final": changed,
                                        "attempts": committed["attempts"][:-1] + [changed]})
    obs.write_bytes(original)

    # A coherent but non-reference interruption is ineligible for the exemption.
    obs = c.root / blocked["path"] / "observation.json"
    blocked["assessment"]["reason"] = "missing_or_invalid_result"
    obs.write_text(json.dumps({k: v for k, v in blocked.items() if k != "observation_sha256"}))
    blocked["observation_sha256"] = sha256(obs)
    path.write_text(json.dumps(committed))
    assert not verified()


def test_ordinary_winner_missing_its_acceptance_parent_is_not_a_refresh(one_shot):
    c = one_shot
    c.start(rounds=1, round_mode="exact")
    c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("B", 12)
    c.run(manager.FinalizeSession)
    committed = state(c.root)
    for key in ("best", "comparison_parent"):
        del committed[key]["parent_reference_at_acceptance"]
    (c.root / "state.json").write_text(json.dumps(committed))
    _, result, _ = delivery.project(c.root, export_id="missing-parent")
    assert not result["acceptance"]["delivery_accepted"]


def test_missing_search_observation_retains_labelled_history(tmp_path):
    root = make_campaign(tmp_path)
    record = state(root)["rounds"][0]
    (root / record["path"] / "observation.json").unlink()
    result, _ = export(root, tmp_path)
    search = result["rounds"][0]
    assert search["verdict"] == "PASS"
    assert search["score"] == record["assessment"]["score"]
    assert search["assessment_ref"] == "source:state.json"
    assert search["assessment_provenance"]["json_pointer"] == "/rounds/0/assessment"
    assert search["assessment_provenance"]["verification"] == "unverified"
    # The independently retained final still supplies its own verified assessment.
    assert result["acceptance"]["assessment_provenance"]["kind"] == "retained_observation"
    assert result["acceptance"]["delivery_accepted"] is True


@pytest.mark.parametrize("phase", ["search", "final"])
def test_oversized_optional_observation_keeps_cached_history_without_reading_it(
    tmp_path, monkeypatch, phase
):
    root = make_campaign(tmp_path)
    value = state(root)
    record = value["final"] if phase == "final" else value["rounds"][0]
    path = root / record["path"] / "observation.json"
    path.write_bytes(b" " * (MAX_DOCUMENT_BYTES + 1))
    original_open = type(path).open

    def bounded_open(self, *args, **kwargs):
        assert self != path, "An oversized observation must not be read, including during recheck"
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(type(path), "open", bounded_open)
    result, output = export(root, tmp_path)
    assert result["completion"]["status"] == "completed"
    historical = result["acceptance"] if phase == "final" else result["rounds"][0]
    assert historical["verdict"] == "PASS"
    assert historical["assessment_provenance"]["kind"] == "cached_state"
    assert result["acceptance"]["delivery_accepted"] is (phase == "search")
    index = json.loads((output / "artifacts.json").read_text())
    entry = next(
        e for e in index["artifacts"] if e["id"] == "source:" + record["path"] + "/observation.json"
    )
    assert entry["availability"] == "unreadable"
    assert entry["integrity"] == "not_checked"
    assert entry["observed_sha256"] is None
    assert entry["sha256"] == record["observation_sha256"]
    assert entry["access"] == "Document exceeds the 8 MiB read limit; bytes were not read"


@pytest.mark.parametrize("name", ["plan.json", "state.json", "campaign.json"])
def test_oversized_required_control_document_prevents_publication(tmp_path, name):
    root = make_campaign(tmp_path)
    (root / name).write_bytes(b" " * (MAX_DOCUMENT_BYTES + 1))
    with pytest.raises(ValueError, match="Required delivery control document"):
        delivery.project(root, export_id="oversized-control")
    output = tmp_path / "delivery"
    receipt = delivery.export_bundle(root, output)
    assert receipt["status"] == "error"
    assert not output.exists()


@pytest.mark.parametrize("binding_state", ["verified", "missing", "mismatch", "bad_revision"])
def test_no_fingerprint_requires_verified_exact_revision_run_and_config(tmp_path, binding_state):
    root = make_campaign(tmp_path)
    value = state(root)
    revision = "a" * 40
    config = root / "fixed-config.json"
    atomic_write_json(config, {"candidate_revision": revision, "parameters": {"batch": 1}})
    config_ref = {"path": config.name, "sha256": sha256(config)}
    run = root / "fixed-run.json"
    atomic_write_json(
        run,
        {
            "candidate_revision": revision,
            "configuration_ref": config_ref,
            "attempt_id": value["final"]["path"].rsplit("/", 1)[-1],
            "protocol_digest": value["plan_digest"],
        },
    )
    binding = {
        "revision": revision,
        "run_ref": {"path": run.name, "sha256": sha256(run)},
        "configuration_ref": config_ref,
    }
    value["best"]["sha256"] = None
    value["best"]["binding"] = binding
    value["final"]["candidate_sha256"] = None
    value["final"]["candidate_binding"] = binding
    if binding_state == "missing":
        run.unlink()
    elif binding_state == "mismatch":
        run.write_text("{}")
    elif binding_state == "bad_revision":
        binding["revision"] = "main"
    rewrite_final(root, value)
    result, _ = export(root, tmp_path)
    assert result["acceptance"]["verdict"] == "PASS"
    assert result["acceptance"]["delivery_accepted"] is (binding_state == "verified")
    assert result["final"]["binding"]["kind"] == (
        "exact_revision" if binding_state == "verified" else None
    )


def test_usage_subtotal_and_session_observation_are_not_added(tmp_path):
    root = make_campaign(tmp_path, scores=(5, 4), usage=True)
    result, _ = export(root, tmp_path)
    rounds, session = result["usage"]["tokens"], result["usage"]["session_tokens"]
    assert rounds["coverage"] == "partial" and rounds["value"]["total_tokens"] == 120
    assert rounds["value"]["cached_input_tokens"] == 50
    assert session["value"]["total_tokens"] == 1200 and session["coverage"] == "unknown"
    assert result["usage"]["device_seconds"]["value"] is None
    assert result["usage"]["cost"]["value"] is None


@pytest.mark.parametrize(
    "direction,before,after,comparable,expected",
    [
        ("minimize", 10, 5, True, (2, 50)),
        ("maximize", 10, 20, True, (2, 100)),
        ("minimize", 0, 5, True, (None, None)),
        ("minimize", 10, 0, True, (None, None)),
        ("maximize", 10, 20, False, (None, None)),
        (None, 10, 20, True, (None, None)),
        ("minimize", 1e308, 1e-308, True, (None, None)),
    ],
)
def test_ratio_semantics(direction, before, after, comparable, expected):
    row = metric(
        {
            "baseline": before,
            "candidate": after,
            "direction": direction,
            "unit": "test",
            "statistic": "median",
        },
        phase="test",
        ref="source:test",
        protocol_ref=None,
        comparable=comparable,
    )
    assert (row["speedup"], row["improvement_pct"]) == expected
    assert row["baseline"] == before and row["candidate"] == after


def test_opaque_archive_authority_does_not_fork_metadata_or_fetch(tmp_path, monkeypatch):
    root = make_campaign(tmp_path)
    manifest = {
        "schema_version": 2,
        "archive": {"url": "https://example.org/archive.tar.gz", "sha256": "b" * 64, "bytes": 123},
    }
    (root / "results").mkdir()
    atomic_write_json(root / "results/artifacts.json", manifest)
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: pytest.fail("network access"))
    _, output = export(root, tmp_path)
    index = json.loads((output / "artifacts.json").read_text())
    assert index["archive_authority_ref"] == "source:results/artifacts.json"
    assert "https://example.org" not in (output / "artifacts.json").read_text()
    assert json.loads((root / "results/artifacts.json").read_text()) == manifest


def test_progress_uses_committed_control_and_a_fixed_clock(tmp_path):
    root = make_campaign(tmp_path, final=False)
    (root / "summary.json").write_text(
        '{"state":"completed","final_assessment":{"verdict":"PASS"}}'
    )
    observed = state(root)["started_at"] + 10
    _, result, _ = delivery.project(root, export_id="progress", observed_at=observed)
    assert result["export"]["kind"] == "progress"
    assert result["completion"]["status"] == "incomplete"
    assert result["usage"]["wall_seconds"]["value"] == pytest.approx(10, abs=1e-6)
    with optimization._locked(root), pytest.raises(ValueError, match="writer is active"):
        delivery.project(root, export_id="busy")


def test_snapshot_retries_whole_projection_on_interleaved_write(tmp_path, monkeypatch):
    root = make_campaign(tmp_path)
    complete = (root / "state.json").read_bytes()
    progress = state(root)
    progress.update(final=None, state="active")
    progress.pop("settled_at")
    atomic_write_json(root / "state.json", progress)
    original = Snapshot.stable
    calls = []

    def interleaved(snapshot):
        calls.append(True)
        if len(calls) == 1:
            (root / "state.json").write_bytes(complete)
        return original(snapshot)

    monkeypatch.setattr(Snapshot, "stable", interleaved)
    result, _ = export(root, tmp_path)
    assert len(calls) == 2
    assert result["completion"]["status"] == "completed"
    assert result["acceptance"]["verdict"] == "PASS"
    monkeypatch.setattr(Snapshot, "stable", lambda self: False)
    with pytest.raises(ValueError, match="consistent snapshot"):
        delivery.project(root, export_id="changing")


def test_publication_conflict_and_write_failure_preserve_committed_records(tmp_path, monkeypatch):
    root = make_campaign(tmp_path)
    _, output = export(root, tmp_path)
    before = (root / "state.json").read_bytes()
    original = (output / "campaign-result.json").read_bytes()
    assert delivery.export_bundle(root, output)["status"] == "error"
    assert (output / "campaign-result.json").read_bytes() == original

    def broken(*args):
        raise OSError("synthetic full disk")

    monkeypatch.setattr(archive, "_write_file", broken)
    failed = tmp_path / "failed"
    assert delivery.export_bundle(root, failed)["status"] == "error"
    assert not failed.exists() and not list(tmp_path.glob(".delivery-*"))
    assert (root / "state.json").read_bytes() == before


def test_post_rename_failure_keeps_identity_for_reconciliation(tmp_path, monkeypatch):
    root = make_campaign(tmp_path)
    output = tmp_path / "uncertain"
    original = archive._sync_directory

    def fail_after_publish(path):
        if output.exists() and path == output.parent:
            raise OSError("synthetic fsync failure")
        original(path)

    monkeypatch.setattr(archive, "_sync_directory", fail_after_publish)
    receipt = delivery.export_bundle(root, output, export_id="same-export")
    assert receipt["status"] == "uncertain" and receipt["export_id"] == "same-export"
    assert delivery.read_bundle(output)["export"]["id"] == "same-export"


@pytest.mark.parametrize(
    "bad_path", ["../outside.py", "/outside.py", "x/../../outside.py", "C:\\outside.py", "link.py"]
)
def test_source_traversal_and_symlinks_are_rejected(tmp_path, bad_path):
    root = make_campaign(tmp_path)
    value = state(root)
    outside = tmp_path / "outside.py"
    outside.write_text("private content")
    if bad_path == "link.py":
        (root / bad_path).symlink_to(outside)
    value["best"]["path"] = bad_path
    atomic_write_json(root / "state.json", value)
    output = tmp_path / "rejected"
    assert delivery.export_bundle(root, output)["status"] == "error"
    assert not output.exists() and outside.read_text() == "private content"


def test_untrusted_text_cannot_inject_html_or_markdown_links(tmp_path):
    root = make_campaign(tmp_path)
    value = state(root)
    payload = "</script><script>alert(1)</script> [click](javascript:alert(2))\n# heading |"
    record = value["rounds"][0]
    record["hypothesis"] = payload
    path = root / record["path"] / "observation.json"
    atomic_write_json(path, {k: v for k, v in record.items() if k != "observation_sha256"})
    record["observation_sha256"] = sha256(path)
    atomic_write_json(root / "state.json", value)
    result, output = export(root, tmp_path)
    assert result["rounds"][0]["hypothesis"] == payload
    html = (output / "report.html").read_text()
    markdown = (output / "report.md").read_text()
    assert "<script" not in html and "</script>" not in html
    assert "[click](javascript:" not in markdown and "<script" not in markdown
    assert 'href="javascript:' not in html


def test_historical_summary_preserves_verdict_without_inventing_rounds_or_binding(tmp_path):
    root = tmp_path / "historical"
    root.mkdir()
    atomic_write_json(
        root / "summary.json",
        {"schema_version": 1, "state": "completed", "final_assessment": {"verdict": "PASS"}},
    )
    result, _ = export(root, tmp_path)
    assert result["acceptance"]["verdict"] == "PASS"
    assert result["acceptance"]["delivery_accepted"] is False
    assert result["rounds"] is None and result["final"] is None
    assert result["completion"]["status"] == "completed"


@pytest.mark.parametrize("external_name", ["external.json", "result.json"])
def test_legacy_and_external_scope_are_not_iterative_acceptance(tmp_path, external_name):
    root = tmp_path / "single"
    root.mkdir()
    atomic_write_json(
        root / "run.lock.json",
        {
            "metric_key": "latency",
            "metric_unit": "ms",
            "direction": "minimize",
            "comparison_scope": "L2",
        },
    )
    atomic_write_json(root / "status.json", {"state": "completed"})
    atomic_write_json(
        root / "evaluation.json",
        {"verdict": "PASS", "baseline": {"median": 10}, "candidate": {"median": 5}},
    )
    result, _ = export(root, tmp_path, "single-export")
    assert result["campaign"]["task_kind"] == "single_experiment"
    assert result["rounds"] is None and result["final"] is None
    assert result["acceptance"]["scope"] == "L2"
    external = root / external_name
    atomic_write_json(
        external,
        {
            "schema_version": 1,
            "kind": "external_optimization_record",
            "candidate_id": "imported",
            "state": "completed",
            "backend": "test",
            "protocol": "test",
            "source_refs": [
                {"path": "evaluation.json", "sha256": sha256(root / "evaluation.json")}
            ],
            "performance_verdict": "PASS",
            "metrics": [{"baseline": 10, "aggregate": 5}],
        },
    )
    result, _ = export(external, tmp_path, "external-export")
    assert result["acceptance"]["verdict"] == "PASS"
    assert result["acceptance"]["locally_revalidated"] is False
    assert result["metrics"][0]["speedup"] is None
    assert result["final"] is None


def test_apps_operation_success_does_not_mean_optimization_completed(tmp_path):
    path = tmp_path / "result.json"
    prepared = {
        "prepared_id": "prepared",
        "schema_version": 1,
        "artifact": {
            "location": "archive/prepared.json",
            "sha256": "a" * 64,
            "size_bytes": 2,
            "media_type": "application/json",
        },
    }
    atomic_write_json(path, preparation_result(prepared_ref=prepared))
    result, _ = export(path, tmp_path)
    assert result["execution"]["outcome"] == "success"
    assert result["completion"]["status"] == "incomplete"
    assert result["acceptance"]["status"] == "not_assessed"


def test_reader_rejects_versions_nonfinite_and_modified_reports(tmp_path):
    root = make_campaign(tmp_path)
    result, output = export(root, tmp_path)
    result["schema_version"] = 2
    with pytest.raises(ValueError, match="Unsupported"):
        validate_result(result)
    for raw in (b'{"x":NaN}', b'{"x":Infinity}', b'{"x":1e400}', b'{"x":0,"x":1}'):
        with pytest.raises(ValueError):
            decode(raw)
    (output / "report.md").write_text("modified")
    with pytest.raises(ValueError, match="integrity"):
        delivery.read_bundle(output)


@pytest.mark.parametrize("name", ["report.md", "report.html", "campaign-result.json"])
@pytest.mark.parametrize("position", [0, -1])
def test_reader_rejects_unique_id_entries_with_duplicate_bundle_locations(tmp_path, name, position):
    root = make_campaign(tmp_path)
    _, output = export(root, tmp_path)
    index_path = output / "artifacts.json"
    index = json.loads(index_path.read_text())
    entry = next(e for e in index["artifacts"] if e["id"] == "bundle:" + name)
    duplicate = {**entry, "id": "duplicate:" + name, "sha256": "0" * 64}
    if position == 0:
        index["artifacts"].insert(0, duplicate)
    else:
        index["artifacts"].append(duplicate)
    atomic_write_json(index_path, index)
    with pytest.raises(ValueError, match="Duplicate delivery bundle location"):
        delivery.read_bundle(output)


def test_export_cli_success_describes_export_not_experiment_verdict(tmp_path, capsys):
    root = make_campaign(tmp_path, final_verdict="FAIL")
    assert main(["export", "--input", str(root), "--output", str(tmp_path / "cli")]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["conclusion"]["acceptance"]["verdict"] == "FAIL"
    assert receipt["report_html"]["label"] == "Open in a browser"


@pytest.mark.parametrize("missing_observation", [False, True])
def test_interrupted_final_is_incomplete_and_keeps_original_inconclusive(
    tmp_path, missing_observation
):
    root = make_campaign(tmp_path)
    value = state(root)
    record = value["final"]
    record["execution"].update(status="timeout", returncode=None)
    record["assessment"].update(status="infrastructure_failure", verdict="INCONCLUSIVE", score=None)
    value["state"] = "blocked"
    execution = root / record["path"] / "execution/execution.json"
    atomic_write_json(execution, record["execution"])
    record["execution_sha256"] = sha256(execution)
    rewrite_final(root, value)
    if missing_observation:
        (root / record["path"] / "observation.json").unlink()
    result, _ = export(root, tmp_path)
    assert result["execution"]["state"] == "blocked"
    assert result["completion"]["status"] == "incomplete"
    assert result["acceptance"]["verdict"] == "INCONCLUSIVE"
    assert result["outcome"]["optimization_speedup"] is None


@pytest.mark.parametrize("missing_observation", [False, True])
@pytest.mark.parametrize("assessment", [None, "PASS", {}])
def test_malformed_assessment_cannot_become_historical_pass(
    tmp_path, missing_observation, assessment
):
    root = make_campaign(tmp_path)
    value = state(root)
    value["final"]["assessment"] = assessment
    rewrite_final(root, value)
    if missing_observation:
        (root / value["final"]["path"] / "observation.json").unlink()
    result, _ = export(root, tmp_path)
    assert result["acceptance"]["status"] == "not_assessed"
    assert result["completion"]["status"] == "incomplete"


def test_frozen_member_change_during_read_cannot_publish_accepted_snapshot(tmp_path, monkeypatch):
    root = make_campaign(tmp_path)
    original = Snapshot.stable
    count = 0

    def changed(snapshot):
        nonlocal count
        count += 1
        (root / "frozen" / f"new-{count}.py").write_text("new file")
        return original(snapshot)

    monkeypatch.setattr(Snapshot, "stable", changed)
    receipt = delivery.export_bundle(root, tmp_path / "changing")
    assert receipt["status"] == "error" and count == 3
    assert "consistent snapshot" in receipt["error"]
    assert not (tmp_path / "changing").exists()


@pytest.mark.parametrize("missing_observation", [False, True])
def test_offline_html_remains_readable_without_scripts_or_network(
        browser, tmp_path, missing_observation):
    root = make_campaign(tmp_path)
    if missing_observation:
        (root / state(root)["final"]["path"] / "observation.json").unlink()
    _, output = export(root, tmp_path)
    page = browser.new_page(java_script_enabled=False, offline=True)
    requests = []
    page.on("request", lambda request: requests.append(request.url))
    page.goto((output / "report.html").as_uri())
    assert page.locator("h1").inner_text() == "RSI result report"
    conclusion = page.locator("body > p").first.inner_text()
    expected = "completed: undetermined" if missing_observation else "completed: improved"
    assert expected in conclusion
    if missing_observation:
        assert "Original assessment: PASS (cached state; unverified)" in conclusion
        assert "Cached historical assessment" in page.locator(".gaps").inner_text()
    assert page.get_by_role("img").count() == 1
    page.locator("details summary").click()
    assert (
        '"schema_id": "inferrsi.campaign-delivery"' in page.locator("details pre").inner_text()
    )
    assert not [url for url in requests if url.startswith(("http:", "https:"))]


@pytest.fixture
def standalone_native_usage(tmp_path, request):
    from inferrsi.harness import manager

    job = tmp_path / "agent-job"
    frozen_input = tmp_path / "native-task.txt"
    frozen_input.write_text("Frozen synthetic task", encoding="utf-8")
    manager.prepare_agent_session(job, prompt="Synthetic Benchmark task", workspace=tmp_path,
                           title="Synthetic", max_seconds=600, frozen_inputs=(frozen_input,))
    manager.dispatch_agent_session(job)
    creation = tmp_path / "creation.json"
    atomic_write_json(creation, {"synthetic_creation": True})
    manager.bind_agent_session(job, host="synthetic", session_id="native-session", receipt=creation)
    root = make_campaign(tmp_path, benchmark=True, usage=True,
                         metrics_policy=getattr(request, "param", None))
    control = state(root)
    observation = {
        "host": "synthetic", "host_id": None, "session_id": "native-session",
        "state": "completed", "native_receipt": {"synthetic_terminal": True},
        "usage_scope": "session_total",
        "usage": {"input_tokens": 1000, "output_tokens": 200, "cached_input_tokens": 500},
        "benchmark_token_coverage": {
            "trial_id": "test", "session_id": "native-session", "scope": "trial_agent_session",
            "campaign_plan_digest": control["plan_digest"],
            "started_at": control["started_at"], "ended_at": control["settled_at"],
            "includes": dict.fromkeys(
                ("pre_start", "retrieval", "failures_retries", "final"), True),
        },
    }
    return root, job, observation


def record_native_usage(job, observation):
    from inferrsi.harness import manager

    path = job.parent / "terminal.json"
    atomic_write_json(path, observation)
    manager.record_agent_session(job, observation=path)


def test_single_benchmark_complete_native_usage_through_export_cli(
    standalone_native_usage, tmp_path, capsys,
):
    root, job, observation = standalone_native_usage
    record_native_usage(job, observation)
    output = tmp_path / "complete-native-report"
    assert main(["export", "--input", str(root), "--output", str(output),
                 "--agent-job", str(job)]) == 0
    capsys.readouterr()
    result = delivery.read_bundle(output)
    tokens = result["benchmark_metrics"]["token_usage"]
    assert tokens["coverage"] == "complete" and tokens["total_tokens"] == 1200
    assert tokens["cached_input_tokens"] == 500
    assert result["usage"]["tokens"]["value"]["total_tokens"] == 120  # Never add round subtotal.
    assert result["usage"]["session_tokens"]["coverage"] == "complete"
    assert "token_usage" not in result["benchmark_metrics"]["missing_reasons"]
    assert not any(g["affects"] == "usage.session_tokens" for g in result["gaps"])
    index = decode((output / "artifacts.json").read_bytes())
    source = next(a for a in index["artifacts"] if a["id"] == tokens["source"])
    assert source["integrity"] == "verified" and source["role"] == "native_usage"
    for entry in index["artifacts"]:
        assert not PurePosixPath(entry["location"]).is_absolute()
        assert not PureWindowsPath(entry["location"]).drive
        assert ".." not in PurePosixPath(entry["location"]).parts
    assert source["source_root"] == "agent-job"
    native_state = next(a for a in index["artifacts"] if a["role"] == "native_state")
    assert (native_state["source_root"], native_state["location"]) == ("agent-job", "state.json")
    campaign_state = next(a for a in index["artifacts"] if a["id"] == "source:state.json")
    assert campaign_state.get("source_root") is None and campaign_state["location"] == "state.json"
    inputs = [a for a in index["artifacts"] if a["role"] == "native_frozen_input"]
    assert len(inputs) == 1 and inputs[0]["integrity"] == "verified"
    assert (inputs[0]["source_root"], inputs[0]["location"]) == (
        "agent-input-0", "native-task.txt")
    for name in ("report.md", "report.html"):
        text = (output / name).read_text(encoding="utf-8")
        assert text.index("Benchmark metrics") < text.index("Token consumption")
        assert "1,200" in text


@pytest.mark.parametrize(
    "location", ["/external/state.json", "C:/external/state.json", "../escape"])
def test_reader_rejects_nonrelative_source_locations(tmp_path, location):
    root = make_campaign(tmp_path)
    _, output = export(root, tmp_path)
    index_path = output / "artifacts.json"
    index = decode(index_path.read_bytes())
    source = next(a for a in index["artifacts"] if a["location_kind"] == "source")
    source["location"] = location
    atomic_write_json(index_path, index)
    with pytest.raises(ValueError, match="Unsafe delivery source path"):
        delivery.read_bundle(output)


@pytest.mark.parametrize("fault", [
    "trial", "session", "start", "end", "scope", "includes", "plan", "running", "workspace",
])
def test_single_benchmark_incomplete_or_mismatched_receipt_stays_unknown(
    standalone_native_usage, tmp_path, fault,
):
    root, job, observation = standalone_native_usage
    coverage = observation["benchmark_token_coverage"]
    if fault == "trial":
        coverage["trial_id"] = "another-trial"
    elif fault == "session":
        coverage["session_id"] = "another-session"
    elif fault == "start":
        coverage["started_at"] += 1
    elif fault == "end":
        coverage["ended_at"] -= 1
    elif fault == "scope":
        coverage["scope"] = "round_only"
    elif fault == "includes":
        coverage["includes"]["failures_retries"] = False
    elif fault == "plan":
        coverage["campaign_plan_digest"] = "0" * 64
    elif fault == "running":
        observation["state"] = "running"
    elif fault == "workspace":
        # A different valid job cannot lend its counters to this campaign.
        from inferrsi.harness import manager

        other = tmp_path / "other"
        other.mkdir()
        job = tmp_path / "other-job"
        manager.prepare_agent_session(
            job, prompt="Other", workspace=other, title="Other", max_seconds=600
        )
        manager.dispatch_agent_session(job)
        manager.bind_agent_session(job, host="synthetic", session_id="native-session",
                            receipt=tmp_path / "creation.json")
    record_native_usage(job, observation)
    _, result, _ = delivery.project(root, export_id="incomplete-usage", agent_job=job)
    tokens = result["benchmark_metrics"]["token_usage"]
    assert tokens["total_tokens"] is None
    assert tokens["coverage"] != "complete"
    assert result["benchmark_metrics"]["missing_reasons"]["token_usage"]


def test_single_benchmark_missing_terminal_receipt_preserves_observed_subtotal(
    standalone_native_usage,
):
    root, job, _ = standalone_native_usage
    _, result, _ = delivery.project(root, export_id="missing-native", agent_job=job)
    tokens = result["benchmark_metrics"]["token_usage"]
    assert tokens["total_tokens"] is None and tokens["observed_tokens"] == 1200


def test_single_benchmark_terminal_receipt_without_counters_preserves_campaign_usage(
    standalone_native_usage,
):
    root, job, observation = standalone_native_usage
    del observation["usage"]
    record_native_usage(job, observation)
    _, original, _ = delivery.project(root, export_id="campaign-usage")
    _, result, _ = delivery.project(root, export_id="native-without-counters", agent_job=job)
    tokens = result["benchmark_metrics"]["token_usage"]
    assert tokens == original["benchmark_metrics"]["token_usage"]
    assert tokens["observed_tokens"] == 1200 and tokens["total_tokens"] is None
    assert result["usage"]["session_tokens"] == original["usage"]["session_tokens"]
    assert any(source["type"] == "native_agent_usage" for source in result["sources"])


@pytest.mark.parametrize(
    "standalone_native_usage", [{}, {"metrics_schema_version": 2}], indirect=True)
def test_native_job_preserves_unsupported_policy_reason(standalone_native_usage):
    root, job, observation = standalone_native_usage
    record_native_usage(job, observation)
    _, original, _ = delivery.project(root, export_id="unsupported-original")
    _, result, _ = delivery.project(root, export_id="unsupported-native", agent_job=job)
    assert result["benchmark_metrics"] == original["benchmark_metrics"]
    assert result["benchmark_metrics"]["missing_reasons"]["token_usage"] == [
        "unsupported_or_legacy_metrics_policy"]


def test_native_frozen_input_change_after_status_prevents_complete_export(
    standalone_native_usage, tmp_path, monkeypatch,
):
    from inferrsi.harness import manager

    root, job, observation = standalone_native_usage
    record_native_usage(job, observation)
    original = manager.agent_session_status

    def changed_after_read(path):
        host = original(path)
        (tmp_path / "native-task.txt").write_text("Changed after status", encoding="utf-8")
        return host

    monkeypatch.setattr(manager, "agent_session_status", changed_after_read)
    output = tmp_path / "changed-native-input"
    result = delivery.export_bundle(root, output, agent_job=job)
    assert result["status"] == "error" and not output.exists()


def test_progress_without_native_observation_preserves_campaign_usage_source(tmp_path):
    from inferrsi.harness import manager

    job = tmp_path / "job"
    manager.prepare_agent_session(job, prompt="Synthetic", workspace=tmp_path,
                           title="Synthetic", max_seconds=600)
    manager.dispatch_agent_session(job)
    receipt = tmp_path / "creation.json"
    atomic_write_json(receipt, {"synthetic_creation": True})
    manager.bind_agent_session(job, host="synthetic", session_id="native-session", receipt=receipt)
    root = make_campaign(tmp_path, benchmark=True, usage=True, final=False)
    _, original, _ = delivery.project(root, export_id="progress-original")
    _, result, _ = delivery.project(root, export_id="progress-native", agent_job=job)
    usage = result["benchmark_metrics"]["token_usage"]
    assert usage == original["benchmark_metrics"]["token_usage"]
    assert usage["source"] == "source:state.json" and usage["observed_tokens"] == 120
    assert "session_tokens" not in result["usage"]


def test_retained_native_receipt_change_invalidates_the_delivery_snapshot(standalone_native_usage):
    root, job, observation = standalone_native_usage
    record_native_usage(job, observation)
    snapshot, result, _ = delivery.project(root, export_id="native-snapshot", agent_job=job)
    assert result["benchmark_metrics"]["token_usage"]["total_tokens"] == 1200
    native_state = decode((job / "state.json").read_bytes())
    receipt = job / native_state["last_observation"]["path"]
    receipt.write_bytes(receipt.read_bytes() + b"\n")
    assert not snapshot.stable()


@pytest.mark.parametrize("execution_state,returncode", [
    ("timeout", None), ("unknown", None), ("failed", -9), ("completed", None),
])
def test_benchmark_abnormal_execution_is_unresolved_through_retained_projection(
    tmp_path, execution_state, returncode,
):
    root = make_campaign(tmp_path, benchmark=True, final=False,
                         execution_state=execution_state, returncode=returncode)
    _, result, _ = delivery.project(root, export_id="abnormal-execution")
    # Preserve the Harness's historical classification and verdict.
    assert result["rounds"][0]["assessment_status"] == "infrastructure_failure"
    assert result["rounds"][0]["execution_state"] == execution_state
    metrics = result["benchmark_metrics"]
    assert metrics["infrastructure_failures"] == 0
    assert metrics["unresolved_steps"] == 1 and metrics["step_coverage"] == "partial"
    assert metrics["assessed_steps"] == metrics["accepted_steps"] == 0


def test_benchmark_confirmed_infrastructure_failure_keeps_separate_count(tmp_path):
    root = make_campaign(tmp_path, benchmark=True, final=False,
                         execution_state="failed", returncode=1)
    _, result, _ = delivery.project(root, export_id="confirmed-infra")
    metrics = result["benchmark_metrics"]
    assert metrics["infrastructure_failures"] == 1 and metrics["unresolved_steps"] == 0
    assert metrics["assessed_steps"] == 0 and metrics["step_coverage"] == "complete"


@pytest.mark.parametrize(
    ("first_matches", "third_expected"),
    [(False, None), (False, "real"), (True, "real")],
)
def test_conflicting_source_refs_keep_mismatch_and_record_gap(
    tmp_path, first_matches, third_expected
):
    evidence = tmp_path / "evidence.txt"
    evidence.write_bytes(b"real evidence bytes\n")
    real_sha = sha256(evidence)
    wrong_sha = "0" * 64
    first_sha, second_sha = (real_sha, wrong_sha) if first_matches else (wrong_sha, real_sha)
    third_ref = {"path": "evidence.txt"}
    if third_expected == "real":
        third_ref["sha256"] = real_sha
    record = {
        "kind": "external_optimization_record",
        "schema_version": 1,
        "candidate_id": "cand-1",
        "state": "completed",
        "metrics": [],
        "source_refs": [
            {"path": "evidence.txt", "sha256": first_sha},
            {"path": "evidence.txt", "sha256": second_sha},
            third_ref,
        ],
    }
    source = tmp_path / "external.json"
    atomic_write_json(source, record)
    output = tmp_path / "bundle"
    receipt = delivery.export_bundle(source, output, export_id="conflict-refs")
    assert receipt["status"] == "published", receipt
    index = json.loads((output / "artifacts.json").read_text(encoding="utf-8"))
    entry = next(a for a in index["artifacts"] if a["location"] == "evidence.txt")
    assert entry["integrity"] == "mismatch"
    assert entry["sha256"] == first_sha
    result = delivery.read_bundle(output)
    assert any(
        g["code"] == "EVIDENCE_UNVERIFIED" and g["affects"] == "source:evidence.txt"
        for g in result["gaps"]
    )


def test_snapshot_corrupt_object_mismatch_survives_subsequent_file_read(tmp_path):
    (tmp_path / "corrupt.json").write_text("{bad json", encoding="utf-8")
    snapshot = Snapshot(tmp_path, "2026-01-01T00:00:00+00:00")
    value, ref = snapshot.object("corrupt.json", "assessment")
    assert value is None
    assert snapshot.entries[ref]["integrity"] == "mismatch"
    assert snapshot.file("corrupt.json", "evidence") == ref
    assert snapshot.entries[ref]["integrity"] == "mismatch"
    assert snapshot.verified([ref]) is False


@pytest.mark.parametrize("order", [("file", "object"), ("object", "file")])
def test_snapshot_oversized_mixed_document_reads_stay_stable_and_detect_mutation(
    tmp_path, monkeypatch, order
):
    from inferrsi.apps.delivery import snapshot as snapshot_module

    monkeypatch.setattr(snapshot_module, "MAX_DOCUMENT_BYTES", 64)
    big = tmp_path / "big.json"
    big.write_bytes(b" " * 65)
    snap = Snapshot(tmp_path, "2026-01-01T00:00:00+00:00")
    refs = []
    for step in order:
        if step == "file":
            refs.append(snap.file("big.json", "artifact", document=False))
        else:
            value, ref = snap.object("big.json", "document")
            assert value is None
            if not refs:
                assert (
                    snap.entries[ref]["access"]
                    == "Document exceeds the 8 MiB read limit; bytes were not read"
                )
            refs.append(ref)
    assert refs[0] == refs[1]
    entry = snap.entries[refs[0]]
    assert entry["availability"] == "unreadable"
    assert entry["observed_sha256"] == sha256(big)
    assert (
        entry["access"]
        == "Document exceeds the 8 MiB read limit; hashed without loading as a document"
    )
    assert "big.json" not in snap.documents
    assert snap.stable() is True

    big.write_bytes(b"x" + b" " * 64)
    assert snap.stable() is False
    with pytest.raises(snapshot_module.SnapshotChanged):
        snap.object("big.json", "document")


def test_snapshot_stable_rechecks_documents_without_artifact_sha256(tmp_path, monkeypatch):
    from inferrsi.apps.delivery import snapshot as snapshot_module

    (tmp_path / "doc.json").write_text('{"ok": true}\n', encoding="utf-8")
    monkeypatch.setattr(
        snapshot_module,
        "sha256",
        lambda path: pytest.fail(f"Unexpected artifact sha256 call for {path}"),
    )
    snap = Snapshot(tmp_path, "2026-01-01T00:00:00+00:00")
    value, ref = snap.object("doc.json", "control")
    assert value == {"ok": True}
    assert snap.entries[ref]["integrity"] == "verified"
    assert snap.stable() is True


def rewrite_same_size(path):
    before = path.stat()
    with path.open("r+b") as stream:
        first = stream.read(1)
        stream.seek(0)
        stream.write(b"x" if first != b"x" else b"y")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
    assert path.stat().st_size == before.st_size


@pytest.mark.parametrize("check", ["stable", "object", "file"])
@pytest.mark.parametrize("mutation", ["rewrite", "replace"])
def test_snapshot_unhashed_document_detects_same_size_changes(
    tmp_path, monkeypatch, check, mutation
):
    from inferrsi.apps.delivery import snapshot as snapshot_module

    monkeypatch.setattr(snapshot_module, "MAX_DOCUMENT_BYTES", 64)
    path = tmp_path / "large.json"
    path.write_bytes(b" " * 65)
    snap = Snapshot(tmp_path, "2026-01-01T00:00:00+00:00")
    value, ref = snap.object(path.name, "assessment")
    assert value is None
    assert snap.object(path.name, "assessment") == (None, ref)
    assert snap.stable() is True
    entry = snap.entries[ref].copy()
    before = path.stat()
    if mutation == "rewrite":
        rewrite_same_size(path)
    else:
        replacement = tmp_path / "replacement.json"
        replacement.write_bytes(b"x" * before.st_size)
        os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
        replacement.replace(path)
    assert path.stat().st_size == before.st_size
    original_open = Path.open

    def reject_document_open(self, *args, **kwargs):
        assert self != path, "A changed unopened document must be rejected before reading"
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", reject_document_open)
    if check == "stable":
        assert snap.stable() is False
    else:
        with pytest.raises(SnapshotChanged):
            getattr(snap, check)(path.name, "assessment")
    assert snap.entries[ref] == entry
    assert snap.stable() is False


@pytest.mark.parametrize("rewrite_before_hash", [True, False])
def test_snapshot_unhashed_document_detects_changes_during_first_hash(
    tmp_path, monkeypatch, rewrite_before_hash
):
    from inferrsi.apps.delivery import snapshot as snapshot_module

    monkeypatch.setattr(snapshot_module, "MAX_DOCUMENT_BYTES", 64)
    path = tmp_path / "large.json"
    path.write_bytes(b" " * 65)
    snap = Snapshot(tmp_path, "2026-01-01T00:00:00+00:00")
    _, ref = snap.object(path.name, "assessment")
    entry = snap.entries[ref].copy()

    def hash_during_rewrite(source):
        if rewrite_before_hash:
            rewrite_same_size(source)
        digest = sha256(source)
        if not rewrite_before_hash:
            rewrite_same_size(source)
        return digest

    monkeypatch.setattr(snapshot_module, "sha256", hash_during_rewrite)
    with pytest.raises(SnapshotChanged):
        snap.file(path.name, "evidence")
    assert snap.entries[ref] == entry
    assert snap.stable() is False


@pytest.mark.parametrize("rewrites", [1, 3])
def test_export_retries_unhashed_document_changes(tmp_path, monkeypatch, rewrites):
    root = make_campaign(tmp_path)
    control = state(root)
    record = control["rounds"][0]
    name = record["path"] + "/observation.json"
    path = root / name
    path.write_bytes(b" " * (MAX_DOCUMENT_BYTES + 1))
    record["observation_sha256"] = sha256(path)
    record["assessment"]["evidence_files"]["observation.json"] = sha256(path)
    atomic_write_json(root / "state.json", control)
    original_file = Snapshot.file
    document_reads = 0

    def rewrite_after_document(self, file_name, role, expected=None, *, document=False):
        nonlocal document_reads
        ref = original_file(self, file_name, role, expected, document=document)
        if file_name == name and document:
            document_reads += 1
            if document_reads <= rewrites:
                rewrite_same_size(path)
        return ref

    monkeypatch.setattr(Snapshot, "file", rewrite_after_document)
    output = tmp_path / "delivery"
    receipt = delivery.export_bundle(root, output, export_id="unhashed-rewrite")
    if rewrites == 1:
        assert document_reads == 2
        assert receipt["status"] == "published", receipt
        result = delivery.read_bundle(output)
        assert any(g["code"] == "EVIDENCE_UNVERIFIED" and g["affects"] == "source:" + name
                   for g in result["gaps"])
        index = json.loads((output / "artifacts.json").read_text(encoding="utf-8"))
        entry = next(item for item in index["artifacts"] if item["location"] == name)
        assert entry["availability"] == "unreadable"
        assert entry["integrity"] == "mismatch"
        assert entry["observed_sha256"] == sha256(path)
    else:
        assert document_reads == 3
        assert receipt["status"] == "error", receipt
        assert "Source changed during export" in receipt["error"]
        assert not output.exists()
