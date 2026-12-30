"""New multistage service plans establish one reference from two cold launches."""

import json
import subprocess
import sys
from math import nextafter
from pathlib import Path

import pytest

from inferrsi.apps.cli import task_intake
from inferrsi.harness.evaluator import _paired_baseline, _s4_matrix, mixed, s4
from inferrsi.harness.evaluator.service_evidence import evaluation_reason
from tests.fixtures.service_reuse import call, diagnose, settings
from tests.fixtures.service_reuse import campaign as campaign
from tests.fixtures.target_review import calibrated_start
from tests.harness.test_s4 import (
    assert_no_prefix_records,
    configuration,
    repetitions,
    start,
    submit,
    task_profile,
)


def read(path):
    return json.loads(path.read_text())


@pytest.mark.parametrize("profile", ["short", "mixed", "long", "media", None])
def test_explicit_sampling_independent_of_client_and_profile(profile):
    config = configuration() if profile else settings()
    if profile:
        config["sampling"]["s4"]["profile"] = profile
    repetitions(config, 12)
    assert _s4_matrix.sampling_policy(config) == {"sampling": "fixed"}
    config["sampling"]["adaptive"] = True
    config["scenarios"][0]["minimum_waves"] = 9
    policy = _s4_matrix.sampling_policy(config)
    assert policy == {
        "sampling": "adaptive", "ci_half_width_pct": 4, "minimum_waves": 9,
        "candidate": {"confidence": 0.9, "minimum_waves": 9},
    }
    for role in ("baseline", "candidate", "final"):
        config["sampling"][role]["repetitions"] = 8
        with pytest.raises(ValueError, match=role):
            _s4_matrix.sampling_policy(config)
        config["sampling"][role]["repetitions"] = 9
    config["objectives"][0]["aggregate"] = "mean"
    with pytest.raises(ValueError, match="median"):
        _s4_matrix.sampling_policy(config)
    config["sampling"]["adaptive"] = False
    del config["scenarios"][0]["minimum_waves"]
    repetitions(config, 3)
    assert _s4_matrix.sampling_policy(config)["sampling"] == "fixed"


def test_merged_reference_reduces_buckets_before_scoring_and_preserves_group_metrics():
    one = {"values": {"a": 100}, "s4_e2e_ms": {"M": 5, "P": 20},
           "s4_groups": [{"e2e": 9, "goodput": 2}]}
    two = {"values": {"a": 100}, "s4_e2e_ms": {"M": 20, "P": 5},
           "s4_groups": [{"e2e": 11, "goodput": 4}]}
    merged = _paired_baseline.merge(configuration(), one, two)
    assert merged["values"]["a"] == pytest.approx(80)
    assert merged["samples"]["a"] == [100, 100]
    assert merged["s4_e2e_ms"] == {"M": 12.5, "P": 12.5}
    assert merged["s4_groups"] == [{"e2e": 10, "goodput": 3}]


def test_task_baseline_uses_merged_latencies_and_replays_legacy_rates():
    cfg = configuration()
    del cfg["sampling"]["s4"]
    cfg["sampling"].update(s4_mode="task", request_profile="mixed")
    one = {"values": {"a": 100}, "s4_e2e_ms": {"M": 5, "P": 20}}
    two = {"values": {"a": 100}, "s4_e2e_ms": {"M": 20, "P": 5}}
    merged = _paired_baseline.merge(cfg, one, two)
    assert merged["values"]["a"] == pytest.approx(80)
    assert merged["samples"]["a"] == [100, 100]
    assert merged["s4_e2e_ms"] == {"M": 12.5, "P": 12.5}
    assert "s4_groups" not in merged
    assert _paired_baseline.merge(cfg, one, two, legacy=True)["values"]["a"] == 100


def test_no_agreement_and_no_self_calibration():
    config = configuration()
    config["sampling"]["baseline"]["repetitions"] = 1
    with pytest.raises(ValueError, match="at least two baseline waves"):
        s4.mode(config, "multistage", new_campaign=True)
    reference = {"1": [[1, [1, 2, 3, 4, 5]]]}
    with pytest.raises(ValueError, match="independent"):
        mixed.calibrate_outputs([reference], 0.965)
    with pytest.raises(ValueError, match="no baseline top-5 agreement"):
        mixed.calibrate_outputs([reference, {"1": [[6, [6, 7, 8, 9, 10]]]}], 0.965)


@pytest.mark.parametrize("waves,profile,business", [
    (3, "mixed", False), (5, "media", True), (8, "short", False),
])
def test_task_uses_formal_window_for_top5_and_kl(campaign, monkeypatch, waves, profile, business):
    monkeypatch.setattr(mixed, "review_prefixes", lambda *_: pytest.fail("unexpected prefix"))
    config = task_profile(campaign, waves, profile, business)
    config["sampling"]["adaptive"] = waves == 8
    result = start(campaign, config)
    root = campaign["root"]
    plan = read(root / "plan.json")
    assert plan["baseline_rule"] == "paired-service/v4"
    assert "mixed_review" not in plan["evaluation_settings"]["sampling"]
    baseline = result["latest_observation"]
    assert evaluation_reason(root, plan, baseline) is None
    path = root / baseline["path"]
    count = min(7, waves)
    for directory in (path, path / "a2"):
        assert len(list((directory / "execution").glob("measure-*"))) == count
    private = root / ".private/s4" / baseline["path"]
    calibration_path = private / "execution/review.json"
    calibration = read(calibration_path)
    assert calibration["rates"] == [100] * count
    assert len(calibration["overlaps"]) == count - 1
    assert "review_required" not in calibration
    assert calibration["threshold"] == 0.965
    assert calibration["kl_limits"] == {"mean": 0, "max": 0}
    assert len(calibration["pilot_kl"]) == count - 1
    second = read(private / "a2/execution/review.json")
    assert not second["review_required"]
    assert second["kl"] is None
    assert not list(path.rglob("requests.json"))
    first = submit(campaign, a=80)["latest_observation"]
    assert first["selected"] and "buckets" in first["assessment"]["performance"]["metrics"]["a"]
    assert evaluation_reason(root, plan, first) is None
    drift = submit(campaign, a=70)["latest_observation"]
    review = drift["execution"]["s4_review"]
    assert not review["top5_alert"] and review["kl"]["passed"]
    assert review["kl"]["mean"] == review["kl"]["max"] == 0
    assert not review["review_required"] and drift["selected"]
    assert evaluation_reason(root, plan, drift) is None
    assert_no_prefix_records(root)
    calibration["rates"][0] += 1
    calibration_path.write_text(json.dumps(calibration))
    assert evaluation_reason(root, plan, baseline)
    assert not call(campaign, "status")["can_finalize"]


@pytest.mark.parametrize("rule", ["paired-service/v1", "paired-service/v2"])
def test_frozen_task_keeps_its_prefix_gate(campaign, monkeypatch, rule):
    with monkeypatch.context() as patch:
        patch.setattr(s4, "BASELINE_RULE", rule)
        baseline = start(campaign, task_profile(campaign, 3, "mixed", False))["latest_observation"]
    root = campaign["root"]
    plan = read(root / "plan.json")
    assert plan["baseline_rule"] == rule
    private = root / ".private/s4" / baseline["path"]
    assert read(private / "a2/execution/review.json")["confirmed_prefixes"] == (
        read(private / "execution/review.json")["prefixes"]
    )
    drift = submit(campaign, a=70)["latest_observation"]
    review = drift["execution"]["s4_review"]
    assert review["kl"]["passed"] and review["review_required"] and not drift["selected"]
    assert evaluation_reason(root, plan, baseline) is None
    assert evaluation_reason(root, plan, drift) is None


@pytest.mark.skipif(sys.platform != "linux", reason="S4 service isolation requires Linux")
@pytest.mark.parametrize("client", ["matrix", "task"])
def test_a2_cannot_recalibrate_on_top5_drift_with_identical_tokens(campaign, client):
    protocol = campaign["repo"].parent / "protocol"
    if client == "matrix":
        config = configuration()
        repetitions(config, 3)
        config["sampling"]["s4"].update(max_tv=0.1, mean_tv=0.1)
        source = Path(__file__).parents[1] / "fixtures/s4_client.py"
        (protocol / source.name).write_text(source.read_text().replace(
            "if latency == 70:", "if payload['binding']['attempt_id'].endswith('-a2'):\n"
            "        top[-1][0] = 9\n    if latency == 70:",
        ))
    else:
        config = task_profile(campaign, 3, "long", False)
        source = protocol / "s4_task_client.py"
        source.write_text(source.read_text().replace(
            "range(5)", "([0, 6, 7, 8, 9] if binding['attempt_id'].endswith('-a2') else range(5))",
        ))
    campaign["config"].write_text(json.dumps(config))
    campaign["start"].append("--multistage")
    call(campaign, "start")
    view = call(campaign, "baseline", expected=2)
    row = view["latest_observation"]
    root = campaign["root"]
    assert view["best"] is None and row["assessment"]["verdict"] == "INCONCLUSIVE"
    assert row["execution"]["failed_launch"] == "a2"
    review = read(root / ".private/s4" / row["path"] / "a2/execution/review.json")
    assert review["threshold"] == 0.965 and review["below_threshold"] == [1, 2, 3]
    assert review["top5_alert"] and "prefix" not in review
    if client == "task":
        assert review["kl"]["missing"] and not review["kl"]["passed"]
    assert read(root / row["path"] / "a2/execution/quality/result.json")["violations"] > 0
    assert evaluation_reason(root, read(root / "plan.json"), row) is None


def test_task_kl_uses_a1_ids_and_replays_supplements_without_more_requests(campaign):
    config = task_profile(campaign, 3, "mixed", False)
    config["sampling"]["kl_limits"] = {"mean": 1, "max": 0}
    with pytest.raises(ValueError, match="Invalid mixed KL limits"):
        s4.mode(config, "multistage", new_campaign=True)
    config["sampling"]["kl_limits"] = {"mean": 0, "max": 0}
    start(campaign, config)
    root = campaign["root"]
    gate, _ = task_intake.campaign_gate(root / "intake.json")
    assert "stable prefixes" not in gate["task_brief"]["quality_gate"]
    assert "truncated KL review with mean <= 0" in gate["task_brief"]["quality_gate"]
    plan = read(root / "plan.json")
    first = submit(campaign, a=79)["latest_observation"]
    report = first["execution"]["s4_review"]
    assert first["selected"] and report["top5_alert"] and report["kl"]["passed"]
    assert report["kl"]["compared"] == 648 * 3
    assert evaluation_reason(root, plan, first) is None
    drift = submit(campaign, a=75, expected=2)["latest_observation"]
    assert drift["assessment"]["verdict"] == "INCONCLUSIVE"
    assert drift["assessment"]["reason"] == "s4_kl_unresolved"
    report = drift["execution"]["s4_review"]
    assert not drift["selected"] and not report["top5_alert"] and not report["kl"]["passed"]
    assert evaluation_reason(root, plan, drift) is None
    path = root / ".private/s4" / first["path"] / "execution/measure-001/requests.json"
    receipt = read(path)
    next(r for r in receipt["requests"] if "sample" in r)["sample"][0].pop()
    path.write_text(json.dumps(receipt))
    assert evaluation_reason(root, plan, first)


@pytest.mark.skipif(sys.platform != "linux", reason="S4 service isolation requires Linux")
def test_latency_matrix_preserves_bucket_reference_without_startup_samples(campaign):
    config = configuration(balanced=False)
    source = Path(__file__).parents[1] / "fixtures/s4_client.py"
    (campaign["repo"].parent / "protocol" / source.name).write_bytes(source.read_bytes())
    campaign["config"].write_text(json.dumps(config))
    campaign["start"] = calibrated_start([*campaign["start"], "--multistage"])
    root = campaign["root"]
    path = root.with_suffix(".review.calibration.json")
    declaration = read(path)
    objective = declaration["objectives"]["a"]
    del objective["baseline_samples"]
    objective["attainable_value"] = 1
    path.write_text(json.dumps(declaration))
    call(campaign, "start")
    view = call(campaign, "baseline")
    reference = view["best"]["measurements"]
    assert set(reference["s4_e2e_ms"]) == {case.kind for case in _s4_matrix.matrix("mixed")}
    assert len(reference["s4_groups"]) == 4
    assert reference["values"]["a"] == sum(reference["samples"]["a"]) / 2
    assert evaluation_reason(root, read(root / "plan.json"), view["latest_observation"]) is None


def task_start(campaign, script, *, adaptive=False, estimate=None, config=None):
    if config is None:
        config = settings()
    config["sampling"].update(s4_mode="task", adaptive=adaptive)
    repetitions(config, 12 if adaptive else 3)
    campaign["config"].write_text(json.dumps(config))
    campaign["start"].append("--multistage")
    with (campaign["repo"].parent / "protocol/protocol.py").open("a") as stream:
        stream.write("\n" + script)
    if estimate is not None:
        campaign["start"] = calibrated_start(campaign["start"])
        path = campaign["root"].with_suffix(".review.calibration.json")
        calibration = read(path)
        for objective in calibration["objectives"].values():
            objective["attainable_value"] = estimate
        path.write_text(json.dumps(calibration))
    return call(campaign, "start")


def test_unequal_first_convergence_and_target_review_use_the_same_two_boot_samples(campaign):
    result = task_start(campaign, """
if phase == "measure":
    doc = json.loads(result_path.read_text())
    for case in doc["scenarios"].values():
        case["latency"] = (102 if attempt.name == "a2" else
                           130 if result_path.parent.name == "measure-003" else 100)
    write(result_path, doc)
""", adaptive=True)
    root = campaign["root"]
    frozen = (root / "plan.json").read_bytes()
    assert "baseline_samples" not in result["target_review"]["objectives"]["a"]
    view = call(campaign, "baseline")
    assert (root / "plan.json").read_bytes() == frozen
    row = view["latest_observation"]
    path = root / row["path"]
    baseline = read(path / "baseline.json")
    assert len(list(path.rglob("service/owner.json"))) == 2
    assert baseline["a1"]["service_id"] != baseline["a2"]["service_id"]
    assert baseline["a1"]["run_id"] != baseline["a2"]["run_id"]
    assert baseline["a1"]["conditions"] == baseline["a2"]["conditions"]
    first = read(path / "execution/a1.json")["measurements"]
    second = read(path / "a2/execution/execution.json")["measurements"]
    assert first["samples"]["a"][2] == 130
    assert first["median_ci"]["n"] == 12 and second["median_ci"]["n"] == 7
    assert baseline["measurements"] == view["best"]["measurements"]
    assert baseline["measurements"]["values"]["a"] == 101
    target = baseline["target_review"]["a"]
    assert target["baseline_samples"] == [100, 102]
    assert target["baseline"] == 101 and target["observed_noise"] == pytest.approx(200 / 101)
    plan = json.loads(frozen)
    assert evaluation_reason(root, plan, row) is None
    a1 = read(path / "execution/a1.json")
    a2 = read(path / "a2/execution/execution.json")
    for field in ("service_id", "run_id"):
        reused = {**a2, "binding": {**a2["binding"], field: a1["binding"][field]}}
        with pytest.raises(ValueError, match="independent"):
            _paired_baseline.result(plan, a1, reused)
    (path / "a2/execution/measure-003/result.json").unlink()
    assert evaluation_reason(root, plan, row)
    assert not call(campaign, "status")["can_finalize"]


def assert_estimate_independent_replay(root, row):
    directory = root / row["path"]
    first = read(directory / "execution/a1.json")
    second = read(directory / "a2/execution/execution.json")
    stored = read(directory / "baseline.json")
    plan = read(root / "plan.json")
    for goal in plan["target_review"]["objectives"].values():
        goal["attainable_value"] = 110 if goal["attainable_value"] == 90 else 90
    replay = _paired_baseline.result(plan, first, second)["baseline"]
    assert replay["assessment"] == stored["assessment"]
    for name, before in stored["target_review"].items():
        after = replay["target_review"][name]
        assert after["decision"] != before["decision"]
        assert after["exceeds_noise"] == before["exceeds_noise"]


@pytest.mark.parametrize("rule,estimate", [
    ("paired-service/v1", 100), ("paired-service/v2", 100), ("paired-service/v3", 100),
    ("paired-service/v4", 100), ("paired-service/v4", 90),
])
def test_frozen_rule_controls_attainability_and_replay(campaign, monkeypatch, rule, estimate):
    root = campaign["root"]
    with monkeypatch.context() as patch:
        patch.setattr(s4, "BASELINE_RULE", rule)
        task_start(campaign, "", estimate=estimate)
    plan = read(root / "plan.json")
    advisory = rule == "paired-service/v4"
    view = call(campaign, "baseline", expected=0 if advisory else 2)
    row = view["latest_observation"]
    target = row["execution"]["baseline"]["target_review"]["a"]
    assert target["baseline_samples"] == [100, 100]
    assert target["decision"] == ("supported" if estimate == 90 else "outside_attainable_range")
    if advisory:
        assert target["exceeds_noise"] and view["best"]["attempt_id"] == row["attempt_id"]
        assert view["next_action"] == "record_bottleneck_diagnosis"
        assert_estimate_independent_replay(root, row)
    else:
        assert view["best"] is None and row["assessment"]["reason"] == "unsupported_target"
        assert "exceeds_noise" not in target
    assert evaluation_reason(root, plan, row) is None


@pytest.mark.parametrize("latency,verdict", [(80, "PASS"), (81, "FAIL")])
def test_advisory_target_allows_first_round_and_replays_noise_gate(campaign, latency, verdict):
    root = campaign["root"]
    args = campaign["start"]
    mode = args.index("--evaluation-mode")
    del args[mode:mode + 2]
    config = settings()
    config["reference_guard"] = {"max_rounds_without_refresh": 7}
    config["sampling"]["s4_mode"] = "task"
    config["objectives"][0].update(gain_threshold=12, final_min_improvement_pct=20)
    config["objectives"][1]["gain_threshold"] = 0
    view = start(campaign, config)
    plan = read(root / "plan.json")
    row = view["latest_observation"]
    assert row["path"] == f"baseline/attempt-{row['attempt_id']}"
    summary = root / row["path"] / "baseline.json"
    original = summary.read_text()
    baseline = json.loads(original)
    assert baseline["rule"] == "paired-service/v4"
    a, b = baseline["target_review"]["a"], baseline["target_review"]["b"]
    assert a["attainable_gain"] == 10 and a["decision"] == "outside_attainable_range"
    assert b["decision"] == "indistinguishable_from_baseline"
    assert evaluation_reason(root, plan, row) is None
    assert a["exceeds_noise"] is True and b["exceeds_noise"] is False
    short = submit(campaign, a=89)["latest_observation"]
    assert not short["selected"] and short["assessment"]["reason"] == "performance_gate_not_met"
    candidate = submit(campaign, a=latency)["latest_observation"]
    assert candidate["selected"]
    final = call(campaign, "final", "--reason", "Check the frozen final target")["final"]
    assert final["assessment"]["verdict"] == verdict
    target = final["assessment"]["performance"]["final_targets"]["a"]
    assert target == {"min_improvement_pct": 20, "passed": verdict == "PASS"}
    assert evaluation_reason(root, plan, final) is None
    a["exceeds_noise"] = False
    summary.write_text(json.dumps(baseline))
    assert evaluation_reason(root, plan, row) == "unverifiable_paired_baseline"
    summary.write_text(original)
    assert evaluation_reason(root, plan, row) is None


@pytest.mark.parametrize("a1,a2", [(98, 102), (100, 110)], ids=["equal", "below"])
def test_noise_blocks_candidates_and_retry_restarts_both(campaign, a1, a2):
    task_start(campaign, f"""
if phase == "measure":
    doc = json.loads(result_path.read_text())
    for case in doc["scenarios"].values():
        case["latency"] = {a2} if attempt.name == "a2" else {a1}
    write(result_path, doc)
""")
    root = campaign["root"]
    view = call(campaign, "baseline", expected=2)
    row = view["latest_observation"]
    assert view["best"] is None and row["assessment"]["verdict"] == "INCONCLUSIVE"
    assert row["assessment"]["reason"] == "unsupported_target"
    assert evaluation_reason(root, read(root / "plan.json"), row) is None
    target = row["execution"]["baseline"]["target_review"]["a"]
    assert target["baseline_samples"] == [a1, a2]
    assert not target["exceeds_noise"]
    assert target["decision"] == "indistinguishable_from_baseline"
    assert_estimate_independent_replay(root, row)
    retry = call(campaign, "baseline", "--retry-of", row["attempt_id"],
                 "--repair-reason", "Check repeatability", expected=2)
    assert retry["best"] is None and retry["latest_observation"]["retry_of"] == row["attempt_id"]
    assert len(list((root / "baseline").rglob("service/owner.json"))) == 4


@pytest.mark.parametrize("rule,target,admitted", [
    ("paired-service/v1", 0.2, True),
    ("paired-service/v2", 0.2, True),
    ("paired-service/v3", 0.2, True),
    ("paired-service/v4", nextafter(0.2, 0), False),
    ("paired-service/v4", 0.2, False),
    ("paired-service/v4", nextafter(0.2, 1), True),
])
def test_decimal_noise_boundary_and_replay(campaign, monkeypatch, rule, target, admitted):
    config = settings()
    a, b = config["objectives"]
    a.update(direction="maximize", threshold_type="absolute", gain_threshold=target)
    b.update(direction="maximize", threshold_type="percentage_point", unit="%",
             gain_threshold=target)
    with monkeypatch.context() as patch:
        patch.setattr(s4, "BASELINE_RULE", rule)
        task_start(campaign, """
if phase in ("warmup", "measure"):
    doc = json.loads(result_path.read_text())
    for case in doc["scenarios"].values():
        case["latency"] = 0.3 if attempt.name == "a2" else 0.1
    doc["scenarios"]["b"]["units"]["b"] = "%"
    write(result_path, doc)
""", config=config)
    root = campaign["root"]
    row = call(campaign, "baseline", expected=0 if admitted else 2)["latest_observation"]
    assert row["assessment"]["verdict"] == ("PASS" if admitted else "INCONCLUSIVE")
    for review in row["execution"]["baseline"]["target_review"].values():
        assert review["baseline_samples"] == [0.1, 0.3]
        if rule == "paired-service/v4":
            assert review["observed_noise"] == 0.2 and review["exceeds_noise"] is admitted
        else:
            assert review["observed_noise"] == 0.19999999999999998
            assert "exceeds_noise" not in review
    assert evaluation_reason(root, read(root / "plan.json"), row) is None


def test_clean_pair_requires_both_service_and_client_receipts(campaign):
    task_start(campaign, "")
    root = campaign["root"]
    row = call(campaign, "baseline")["latest_observation"]
    plan = read(root / "plan.json")
    directory = root / row["path"]
    for name, field, value in [
        ("execution/warmup-001/result.json", "scenarios", {}),
        ("a2/execution/quality/execution.json", "returncode", 2),
        ("a2/execution/stop/result.json", "status", "failed"),
        ("a2/service/owner.json", "ended_at", None),
        ("service/owner.json", "argv", ["unexpected-service"]),
        ("a2/execution/execution.json", "final_baseline", {}),
    ]:
        path = directory / name
        before = path.read_bytes()
        path.write_text(json.dumps({**read(path), field: value}))
        assert evaluation_reason(root, plan, row), name
        path.write_bytes(before)
    assert evaluation_reason(root, plan, row) is None


def test_baseline_cannot_skip_quality_for_candidate_early_stop(campaign):
    row = start(campaign, configuration())["latest_observation"]
    root = campaign["root"]
    plan = read(root / "plan.json")
    path = root / row["path"] / "a2/execution/execution.json"
    run = read(path)
    assert evaluation_reason(root, plan, row) is None
    quality, = (step for step in run["steps"] if step["id"] == "quality")
    quality.update(status="skipped", reason="s4_early_stop")
    path.write_text(json.dumps(run))
    assert evaluation_reason(root, plan, row)


def test_fixed_task_stops_dispatch_on_unbound_wave(campaign):
    task_start(campaign, """
if phase == "measure" and result_path.parent.name == "measure-001":
    doc = json.loads(result_path.read_text())
    doc["binding"]["service_id"] = "wrong-service"
    write(result_path, doc)
""")
    view = call(campaign, "baseline", expected=2)
    row = view["latest_observation"]
    directory = campaign["root"] / row["path"]
    assert row["assessment"]["verdict"] == "INCONCLUSIVE" and view["best"] is None
    assert not (directory / "execution/measure-002").exists()
    assert not (directory / "a2").exists()


@pytest.mark.parametrize("compatible", [True, False])
def test_retained_quality_reference_preserves_source_and_requires_a2(campaign, compatible):
    config = settings()
    config["sampling"]["s4_mode"] = "task"
    config["quality"].pop("threshold")
    config["quality"].update(
        mode="baseline_comparison", tolerance=0, reference_path="reference.json",
    )
    repo = campaign["repo"]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    reference = {
        "status": "completed", "conditions": config["conditions"],
        "revision": revision,
        "service_id": "previous-service", "run_id": "previous-run",
        "dataset": "synthetic", "scorer": "exact-v1" if compatible else "incompatible",
        "unit": "points", "samples": 2, "quality": 1,
    }
    (repo.parent / "protocol/reference.json").write_text(json.dumps(reference))
    campaign["config"].write_text(json.dumps(config))
    campaign["start"].append("--multistage")
    call(campaign, "start")
    view = call(campaign, "baseline", expected=0 if compatible else 2)
    row = view["latest_observation"]
    root = campaign["root"]
    path = root / row["path"]
    if not compatible:
        assert view["best"] is None and not (path / "a2").exists()
        return
    retained, = (s for s in row["execution"]["steps"] if s["id"] == "quality")
    assert retained["result"] == reference
    measured = read(path / "a2/execution/quality/result.json")
    assert measured["binding"] == row["execution"]["baseline"]["a2"]
    assert evaluation_reason(root, read(root / "plan.json"), row) is None


def test_a2_quality_is_required(campaign):
    task_start(campaign, """
if phase == "quality" and attempt.name == "a2":
    doc = json.loads(result_path.read_text())
    write(result_path, {**doc, "quality": 0})
""")
    view = call(campaign, "baseline", expected=2)
    row = view["latest_observation"]
    assert view["best"] is None and row["execution"]["failed_launch"] == "a2"
    root = campaign["root"]
    assert evaluation_reason(root, read(root / "plan.json"), row) is None
    assert row["assessment"]["verdict"] == "INCONCLUSIVE"
    assert read(campaign["root"] / row["path"] / "a2/execution/quality/result.json")["quality"] == 0


@pytest.mark.parametrize("profile", ["short", "long", "media"])
@pytest.mark.parametrize("adaptive", [False, True])
def test_paired_matrix_uses_actual_launch_noise(campaign, profile, adaptive):
    config = configuration()
    cases = _s4_matrix.matrix(profile)
    policy = config["sampling"]["s4"]
    policy.update(profile=profile, noise_pct=[] if profile == "media" else [1] * 4)
    config["quality"] = _s4_matrix.quality(profile)
    config["scenarios"][0].update(
        workload=profile, requests=len(cases), required_successes=len(cases),
    )
    config["objectives"][0]["bucket_regression_pct"] = {r.kind: 10 for r in cases}
    if adaptive:
        repetitions(config, 9)
        config["sampling"].update(adaptive=True, ci_half_width_pct=10000)
    view = start(campaign, config)
    baseline = view["latest_observation"]
    root = campaign["root"]
    pair = read(root / baseline["path"] / "baseline.json")
    reference = pair["measurements"]
    values = reference["samples"]["a"]
    assert values[0] > values[1]
    assert pair["target_review"]["a"]["observed_noise"] == pytest.approx(
        100 * abs(values[0] - values[1]) / reference["values"]["a"]
    )
    assert len(reference["s4_groups"]) == (0 if profile == "media" else 4)
    assert reference["values"]["a"] == _s4_matrix.geomean_rate(reference["s4_e2e_ms"])
    assert view["best"]["measurements"] == reference
    assert len(baseline["execution"]["s4_review"]["rates"]) == (7 if adaptive else 2)
    assert evaluation_reason(root, read(root / "plan.json"), baseline) is None


def test_second_launch_exhaustion_is_replayed_from_the_second_window(campaign):
    task_start(campaign, """
if phase == "measure" and attempt.name == "a2":
    doc = json.loads(result_path.read_text())
    if int(result_path.parent.name.split("-")[-1]) % 2:
        doc["scenarios"]["a"]["latency"] = 150
    write(result_path, doc)
""", adaptive=True)
    root = campaign["root"]
    view = call(campaign, "baseline", expected=2)
    row = view["latest_observation"]
    assert view["best"] is None and row["execution"]["failed_launch"] == "a2"
    assert row["assessment"]["reason"] == "median_ci"
    assert row["execution"]["measurements"] is None
    assert evaluation_reason(root, read(root / "plan.json"), row) is None
    child = root / row["path"] / "a2/execution"
    assert read(child / "execution.json")["median_ci"]["n"] == 12
    (child / "measure-012/result.json").unlink()
    assert evaluation_reason(root, read(root / "plan.json"), row)


@pytest.mark.parametrize("change", ["budget", "estimator", "mixed_review"])
def test_incompatible_plans_rejected_before_session_creation(campaign, change):
    config = settings()
    config["sampling"].update(s4_mode="task", adaptive=True)
    repetitions(config, 8)
    if change == "budget":
        config["sampling"]["final"]["repetitions"] = 6
    elif change == "estimator":
        config["objectives"][0]["aggregate"] = "mean"
    else:
        from tests.harness import test_s4_mixed as old

        config = old.configuration(campaign["repo"].parent / "protocol", old.calibrate())
    campaign["config"].write_text(json.dumps(config))
    campaign["start"].append("--multistage")
    with pytest.raises(SystemExit):
        call(campaign, "start")
    assert change != "mixed_review" or "mixed_review" in campaign["capsys"].readouterr().err
    assert not campaign["root"].exists()


def test_ordinary_task_adaptive_refresh_candidate_and_final_have_independent_windows(campaign):
    config = settings()
    config["sampling"].update(s4_mode="task", adaptive=True)
    repetitions(config, 9)
    start(campaign, config)
    root = campaign["root"]
    first = submit(campaign, a=80)["latest_observation"]
    assert first["selected"]
    changed = root.parent / "conditions.json"
    changed.write_text(json.dumps({**first["conditions"], "id": "next", "workload": "next"}))
    refresh = call(
        campaign, "refresh-references", "--reason", "Updated workload", "--conditions", changed,
    )
    runs = refresh["latest_observation"]["execution"]["runs"]
    assert len(runs) == 2
    diagnose(campaign)
    current = submit(campaign, a=70)["latest_observation"]
    assert current["selected"]
    final = call(campaign, "final", "--reason", "Independent task measurement")["final"]
    assert final["assessment"]["verdict"] == "PASS"
    for run in [first["execution"], *runs, current["execution"], final["execution"]]:
        measured = run["measurements"]
        assert measured["median_ci"]["n"] == (5 if run in (
            first["execution"], current["execution"],
        ) else 7)
        assert measured["median_ci"]["median"] == measured["values"]["a"]
        assert "s4_review" not in run
    assert evaluation_reason(root, read(root / "plan.json"), current) is None
    (root / current["path"] / "execution/measure-008").mkdir()
    assert evaluation_reason(root, read(root / "plan.json"), current)
