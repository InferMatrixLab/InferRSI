"""Evaluate pre-settlement GPU S1 forecasts against frozen service outcomes."""

import json
import math
import sys

import pytest
from gpu_screening import account, replay


@pytest.fixture
def settings():
    return {
        "ranking": ["rate"],
        "objectives": [
            {
                "id": "rate",
                "threshold_type": "relative_percent",
                "direction": "maximize",
                "gain_threshold": 5,
                "parent_regression_limit": 2,
                "bucket_regression_pct": {"S": 5},
            }
        ],
        "conditions": {
            "effective_config": {"hardware_profile": {"serve_args": ["--max-num-seqs", "4"]}},
        },
        "sampling": {"s4": {"concurrency": 8}},
    }


def test_stratified_directions_and_risk(settings):
    def sample(parent, cap, actual, point, advice, promotable):
        return dict(
            track="config",
            parent_id=parent,
            parent_max_capture=4,
            max_capture=cap,
            s1="completed",
            s1_advice=advice,
            s1_phys_relative_change=0 if cap >= 4 else 0.1,
            s1_relative_change=100 / (100 + point) - 1,
            actual_relative_change=100 / (100 + actual) - 1,
            promotable=promotable,
        )

    rows = [
        sample("a", 4, 5, 5, "regression", False),
        sample("a", 8, 4, 4, "unknown", False),
        sample("a", 2, -2, -2, "regression", False),
        sample("b", 4, 8, 9, "unknown", True),
    ]
    result = account.evaluate(rows, settings)
    assert result["decode_width"] == 4
    group = result["tracks"]["config"]
    assert "ablation" not in group
    assert group["observed"] == {"improvement": 2, "flat": 1, "regression": 1}
    assert group["balanced_accuracy"] == group["regression_recall"] == 1
    assert group["coverage"] == group["direction_error"] == 0.5
    assert group["false_prune_improved"]["rate"] == 0.5
    assert group["false_prune_promotable"]["rate"] == 0
    assert group["point"]["compared_pairs"] == 3
    parent = group["by_parent"]["a"]
    assert parent["point"]["rho"] == 1
    assert parent["capture_rule"]["tie_fraction"] == pytest.approx(1 / 3)
    assert parent["physical"]["pair_accuracy"] == pytest.approx(2.5 / 3)
    tied = parent["capture"]["kept"]["physical"]
    assert tied["status"] == "not_estimable" and tied["rho"] is None
    assert tied["compared_pairs"] == 1 and tied["pair_accuracy"] == 0.5
    assert parent["capture"]["lost"]["point"]["status"] == "not_estimable"


def test_report_scores_frozen_m0_forecasts_without_other_models(tmp_path, settings):
    def forecast(delta):
        return dict(
            mean_log=delta,
            relative_change=math.expm1(delta),
            advice="improvement" if delta < 0 else "regression" if delta > 0 else "unknown",
            variance=0.0001,
            calibrated_variance=0.01,
        )

    for name, delta in (
        ("partial", 0.1),
        ("up", -0.1),
        ("flat", 0),
        ("down", 0.1),
        ("pending", 0.1),
    ):
        attempt = tmp_path / ".private/gpu_s1" / name
        attempt.mkdir(parents=True)
        model = forecast(delta)
        if name == "partial":
            del model["calibrated_variance"]
            del model["variance"]
        prediction = dict(
            parent_id="other" if name == "pending" else "base",
            status="completed",
            track="config",
            active_expert="M0",
            models={"M0": model},
            relative_change=model["relative_change"],
            advice=model["advice"],
            bucket_limit_risk={"parent": {"S": True}, "initial": {"S": None}},
            parent_max_capture=4,
            max_capture=4 if delta <= 0 else 2,
        )
        (attempt / "s1.json").write_text(json.dumps(dict(attempt_id=name, s1=prediction)))
        if name != "pending":
            # Feedback must not replace a missing forecast or overwrite a frozen prediction.
            feedback = dict(
                actual_relative_change=math.expm1(delta),
                promotable=delta < 0,
                models={"M0": forecast(-delta)},
            )
            (attempt / "feedback.json").write_text(json.dumps(feedback))

    data = account.report(tmp_path, settings=settings)
    assert all(row["active_expert"] == "M0" for row in data["attempts"])
    assert data["attempts"][0]["bucket_limit_risk"]["parent"]["S"] is True
    assert data["evaluation"]["predicted_bucket_violations"] == {"parent": {"S": 5}, "initial": {}}
    track = data["evaluation"]["tracks"]["config"]
    assert track["n"] == 5 and track["point"]["n"] == 4
    assert "ablation" not in track and track["n_scored"] == 3
    assert track["nll"] == pytest.approx(0.5 * math.log(2 * math.pi * 0.01))
    assert track["interval_coverage_90"] == track["balanced_accuracy"] == 1
    assert track["coverage"] == 0.8
    assert track["by_parent"]["base"]["capture"]["kept"]["point"]["rho"] == 1
    assert track["by_parent"]["other"]["missing_observation"] == 1
    assert track["by_parent"]["other"]["nll"] is None


def test_unusable_distribution_preserves_point_and_risk_denominators(settings):
    settings["gpu_screening"] = {"window": {"entry": "policy.py"}}
    forecast = dict(mean_log=math.log1p(0.1), variance=0.01)
    prediction = dict(
        s1="completed", s1_relative_change=0.1, s1_advice="regression", models={"M0": forecast}
    )
    rows = [
        dict(prediction, actual_relative_change=-0.1, promotable=True),
        dict(prediction, actual_relative_change=0.1, models={"M0": dict(forecast, variance=0)}),
        dict(s1="completed", s1_advice="unknown", actual_relative_change=0.1),
        dict(s1="skipped", track="unclassified", actual_relative_change=-0.1, promotable=True),
        dict(s1="inconclusive", actual_relative_change=0.1),
        dict(s1=None, actual_relative_change=0.1),
    ]
    result = account.evaluate(rows, settings)["tracks"]["scheduler"]
    assert result["n"] == 6 and result["point"]["n"] == 2
    assert result["n_scored"] == 1 and result["interval_coverage_90"] == 0
    assert result["unknown"] == result["missing_prediction"] == 1
    assert result["skipped"] == result["inconclusive"] == 1
    assert result["coverage"] == 2 / 6 and result["regression_recall"] == 1 / 4
    assert result["false_prune_improved"]["rate"] == result["false_prune_promotable"]["rate"] == 0.5


def test_bucket_median_absolute_error_uses_milliseconds(settings):
    rows = [
        dict(s1="completed", predicted_buckets={"D": {"ttft": 83}}, buckets={"D": {"ttft": t}})
        for t in (17, 82, 140)
    ]
    result = account.evaluate(rows, settings)
    assert result["bucket_mdae_ms"]["D.ttft"] == 57
    assert result["bucket_mape"]["D.ttft"] == pytest.approx((66 / 17 + 1 / 82 + 57 / 140) / 3)


@pytest.mark.parametrize("key", ["diagnostics", "evolution"])
def test_progress_counts_current_and_retained_diagnostics(tmp_path, key):
    directory = tmp_path / ".private/gpu_s1/adaptive"
    directory.mkdir(parents=True)
    engine = account.AdaptiveS1Engine()
    old = dict(engine.to_dict(), schema_version=2)
    del old["des_state"]
    (directory / "legacy.json").write_text(json.dumps(old))
    data = dict(observed_rounds=98, history=[dict(version=v) for v in (2, 3)])
    engine.des_state = {"fitted_revision": 3, key: {"scheduler": data}}
    engine.save(directory / "v3-0.json")
    legacy, progress = account.report(tmp_path)["adaptive_progress"]
    assert legacy["early_half"] == {"count": 0}
    assert progress["observed_rounds"] == 98 and progress["active_expert"] == "M0"
    assert progress["calibration_version"] == 3
    track = progress["tracks"]["scheduler"]
    assert "training_pairs" not in track and "retained_pairs" not in track
    assert track["window_observations"] == 1 and track["retained_history"] == 2


def test_progress_uses_des_version_even_before_the_first_eligible_outcome():
    engine = account.AdaptiveS1Engine(learn_residuals=False)
    engine.des_state = dict(prefill_attention="causal", fitted_revision=2)
    progress = account._progress(engine)
    assert progress["calibration_version"] == 2 and progress["active_expert"] == "M0"
    assert progress["observed_rounds"] == 0 and progress["tracks"] == {}


def test_private_account_separates_costs_and_settled_evidence(tmp_path, settings):
    directory = tmp_path / ".private/gpu_s1"
    directory.mkdir(parents=True)
    group = dict(
        scope={"stage_id": "a"}, scope_key={"v": 1, "stage_id": "a"}, preparation_seconds=2
    )
    (directory / "history.json").write_text(json.dumps({"groups": [group]}))
    predicted = dict(
        status="completed",
        advice="unknown",
        relative_change=0.0,
        surrogate={"weighted_error": 0.004, "pair_error": 0.002},
        timings={"build_seconds": 1},
        predicted_buckets={"S": {"ttft": 2, "tpot": 3, "e2e": 11}},
        parent_buckets={"S": {"e2e": 10}},
        initial_buckets={"S": {"e2e": 12}},
    )
    for name, s1 in (
        ("ready", predicted),
        ("skipped", {"status": "skipped", "reason": "hot_switch"}),
        ("inconclusive", {"status": "inconclusive", "advice": "unknown"}),
        ("absent", None),
        ("final", predicted),
    ):
        path = directory / name
        path.mkdir()
        if s1:
            doc = dict(
                stage_id="a",
                scope={"stage_id": "a", "v": 1},
                attempt_id=name,
                s1=s1,
                budget_seconds=2,
                elapsed_seconds=0.4,
            )
            (path / "s1.json").write_text(json.dumps(doc))
        feedback = dict(
            kind="final" if name == "final" else "round",
            track="scheduler",
            parent_id="base",
            actual_relative_change=-0.1,
            promoted=False,
            promotable=True,
            timings={"settlement_seconds": 0.002},
        )
        if name == "ready":
            feedback.update(
                buckets={"S": {"ttft": 1, "tpot": 3, "e2e": 10}},
                trace_match={"compared": {"chunks": 2}, "matches": {"chunks": 1}},
            )
        (path / "feedback.json").write_text(json.dumps(feedback))

    data = account.report(tmp_path, settings=settings)
    assert len(data["attempts"]) == 2
    for row in data["attempts"]:
        assert row["actual_share_seconds"] == 1
        assert row["total_seconds"] == 1.4 and not row["over_budget"]
    scores = data["evaluation"]
    track = scores["tracks"]["scheduler"]
    assert track["n"] == track["false_prune_promotable"]["denominator"] == 4
    assert track["unknown"] == track["skipped"] == track["inconclusive"] == 1
    assert track["missing_prediction"] == 1
    assert scores["skip_reasons"] == {"hot_switch": 1}
    assert scores["skipped_s1_seconds"] == 0.4
    assert scores["trajectory"]["chunks"]["fraction"] == 0.5
    assert scores["bucket_mape"] == pytest.approx({"S.ttft": 1, "S.tpot": 0, "S.e2e": 0.1})
    assert scores["predicted_bucket_violations"] == {"parent": {"S": 1}, "initial": {"S": 0}}
    assert scores["surrogate"] == predicted["surrogate"]
    assert scores["timings"]["build_seconds"]["median"] == 1
    assert scores["timings"]["settlement_seconds"]["p95"] == 0.002
    assert scores["timings"]["skipped_seconds"]["n"] == 1
    feedback = directory / "ready/feedback.json"
    stale = dict(json.loads(feedback.read_text()), updates=[{"pre_relative_change": 0.1}])
    feedback.write_text(json.dumps(stale))
    with pytest.raises(ValueError, match="prediction changed"):
        account.report(tmp_path, settings=settings)


def test_chronological_replay_uses_frozen_objective(tmp_path, settings):
    (tmp_path / "plan.json").write_text(json.dumps({"evaluation_settings": settings}))
    predictions = tmp_path / "predictions.csv"
    rounds = tmp_path / "rounds.csv"
    predictions.write_text(
        "round,parent,state,observed,estimate,physical,advice,selected,s1_ms\n"
        "1,root,completed,25,25,-0.2,unknown,True,1\n"
        "2,a,completed,25,0,0,unknown,False,2\n"
        "3,a,completed,25,-2,0.1,unknown,False,3\n"
    )
    rounds.write_text(
        "round,attempt_id,parent,rate_change_pct,actual_latency_change_pct,quality,cleanup,"
        "verdict,selected,prediction_before_start\n"
        "1,a,0,25,-20,True,True,PASS,True,True\n"
        "2,b,1,25,-20,True,True,FAIL,False,True\n"
        "3,c,1,25,-20,True,True,FAIL,False,True\n"
    )
    result = account.historical_report(tmp_path, predictions, rounds)
    group = result["tracks"]["scheduler"]
    assert group["false_prune_improved"]["upper_95"] == pytest.approx(0.63159685)
    assert group["false_prune_promotable"]["denominator"] == 1
    assert group["by_parent"]["1"]["n"] == 2
    assert group["balanced_accuracy"] is None
    rounds.write_text(rounds.read_text().replace("PASS,True,True", "PASS,True,False"))
    with pytest.raises(ValueError, match="non-chronological"):
        account.historical_report(tmp_path, predictions, rounds)


@pytest.mark.parametrize(
    "option,missing",
    [
        ("--replay-csv", "parent, physical"),
        ("--rounds-csv", "prediction_before_start"),
        ("--rounds-csv", "parent_max"),
    ],
)
def test_replay_cli_identifies_incomplete_headers(
    tmp_path, settings, monkeypatch, capsys, option, missing
):
    (tmp_path / "plan.json").write_text(json.dumps({"evaluation_settings": settings}))
    headers = {
        "--replay-csv": "round,parent,state,observed,estimate,physical,advice,selected,s1_ms",
        "--rounds-csv": (
            "round,attempt_id,parent,rate_change_pct,actual_latency_change_pct,quality,cleanup,"
            "verdict,selected,prediction_before_start,max_capture,parent_max"
        ),
    }
    args = ["account.py", str(tmp_path)]
    for flag, header in headers.items():
        path = tmp_path / f"{flag[2:]}.csv"
        if flag == option:
            header = ",".join(k for k in header.split(",") if k not in missing.split(", "))
        path.write_text(header + "\n")
        args.extend([flag, str(path)])
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as error:
        account.main()
    output = capsys.readouterr()
    assert error.value.code == 2 and not output.out
    assert (
        f"error: {option} " in output.err and f"missing required columns: {missing}" in output.err
    )
    assert "Traceback" not in output.err


@pytest.mark.parametrize("entry", ["policy.py", replay.SCHEDULER])
def test_independent_comparison_holds_out_candidate_until_prediction(
    tmp_path, settings, monkeypatch, entry
):
    real = entry == replay.SCHEDULER
    policy = (
        {"vllm_driver": {"site_packages": "/env/site-packages"}}
        if real
        else {"window": {"entry": entry}}
    )
    settings.update(protocol_id="test", gpu_screening=policy)
    settings["sampling"]["s4"]["profile"] = "mixed"
    settings["objectives"][0]["key"] = "geomean_e2e_rate"
    plan = dict(evaluation_settings=settings, candidate_name="candidate")
    source, candidate, work = (tmp_path / name for name in ("reference", "held_out", "work"))
    for directory in (source, candidate):
        tree = directory / "baseline/candidate"
        (tree / entry).parent.mkdir(parents=True)
        (tree / entry).write_text("raise AssertionError('host import')")
        (directory / "plan.json").write_text(json.dumps(plan))
    ledger = source / ".private/s4/baseline/execution/measure-001"
    ledger.mkdir(parents=True)
    (ledger / "s4.json").write_text("{}")
    events = []

    def read_baseline(session, plan):
        events.append(session.name)
        record = dict(attempt_id=session.name, execution={"measurements": {}})
        metrics = {"rate": 2 if session == source else 3, "D.tpot": 4, "X.e2e": 8}
        return record, metrics, [metrics]

    def begin(root, plan, pending, buckets, *, file_buckets, input_roots, prewarm):
        assert input_roots == (source, candidate)
        assert (input_roots[1] / pending["path"] / "candidate" / entry).is_file()
        assert buckets == ["R2_scheduler"] and file_buckets == [entry]
        assert prewarm == real
        events.append("predict")
        path = replay._gpu_s1._path(root, pending, "s1")
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"s1": {"reason": "cpu_isolation_unavailable"}}))

    monkeypatch.setattr(replay, "_baseline", read_baseline)
    monkeypatch.setattr(replay._gpu_s1, "record_settlement", lambda *args: events.append("settle"))
    monkeypatch.setattr(replay._gpu_s1, "begin", begin)
    result = replay.compare(source, candidate, work, prewarm=real)
    assert events == ["reference", "settle", "predict", "held_out"]
    assert result["status"] == "inconclusive" and result["predicted_pct"] is None
    assert result["measured_pct"] == {"rate": 50, "D.tpot": 0, "X.e2e": 0}

    settings["sampling"]["s4"]["concurrency"] = 2
    (candidate / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="identical frozen"):
        replay.compare(source, candidate, work)


def test_parent_holdout_freezes_before_promotion_and_defers_all_sibling_labels(
    tmp_path, settings, monkeypatch
):
    source, root = tmp_path / "source", tmp_path / "replay"
    source.mkdir()
    root.mkdir()
    settings["gpu_screening"] = {"deployment": {"entry": "deployment.json"}}
    plan = {"candidate_name": "candidate", "evaluation_settings": settings}
    (source / "plan.json").write_text(json.dumps(plan))
    rows = [dict(kind="baseline", attempt_id="base", path="baseline")]
    for i, parent in enumerate(("base", "base", "r2", "r2", "r4"), 1):
        rows.append(
            dict(
                kind="round",
                attempt_id=f"r{i}",
                path=f"r{i}",
                round_number=i,
                parent=dict(attempt_id=parent),
                selected=i in (2, 4),
            )
        )
    (source / "state.json").write_text(json.dumps({"attempts": rows}))
    (source / ".private").mkdir()
    for kind in ("l0", "admission"):
        replay._l1_timing.evidence_path(source, "r2", kind).write_text("{}")
    events = []

    def report(root, *, settings, attempt_ids):
        assert attempt_ids == {"r3", "r4"}
        return {
            "evaluation": {"timings": {}},
            "attempts": [{"calibration_version": v} for v in versions],
        }

    versions = [0, 0]
    monkeypatch.setattr(replay, "report", report)

    def predict(root, plan, row, *, source, freeze_calibration, prewarm):
        assert source == tmp_path / "source"
        assert not prewarm
        assert freeze_calibration == (row["attempt_id"] == "r4")
        events.append(("predict", row["attempt_id"]))

    monkeypatch.setattr(replay._gpu_s1, "predict", predict)
    monkeypatch.setattr(
        replay._gpu_s1,
        "record_settlement",
        lambda root, plan, row: events.append(("record_settlement", row["attempt_id"])),
    )
    with pytest.raises(ValueError, match="promoted"):
        replay.replay(source, root, holdout_parent=1)
    result = replay.replay(source, root, holdout_parent=2)["evaluation"]
    assert replay._l1_timing.evidence_path(root, "r2", "l0").read_text() == "{}"
    assert not replay._l1_timing.evidence_path(root, "r2", "admission").exists()
    assert result["holdout"] == dict(
        parent_id="r2", round_number=2, attempts=2, calibration_version=0
    )
    assert result["timings"]["full_settlement_seconds"]["n"] == 2
    assert events == [
        ("record_settlement", "base"),
        ("predict", "r1"),
        ("record_settlement", "r1"),
        ("predict", "r3"),
        ("predict", "r4"),
        ("record_settlement", "r3"),
        ("record_settlement", "r4"),
    ]
    versions[1] = 1
    with pytest.raises(ValueError, match="Calibration changed"):
        replay.replay(source, root, holdout_parent=2)
