"""Request-driven performance and precision checks for service-reuse campaigns."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.harness import executor
from inferrsi.harness.evaluator import _s4_matrix, s4
from inferrsi.harness.evaluator.screening_replay import replay_screening_attempt_evidence as replay
from inferrsi.harness.evaluator.service_evidence import evaluation_reason
from inferrsi.harness.executor.serving.hardware import configure_hardware
from inferrsi.harness.executor.serving.s4 import configure, configure_task
from inferrsi.harness.manager import _runtime
from tests.fixtures.service_reuse import begin, call, diagnose, settings
from tests.fixtures.service_reuse import campaign as campaign
from tests.harness.test_service_reference_evidence import assert_round_blocked


def configuration(*, builtin=True, balanced=True):
    config = settings()
    config["scenarios"] = [
        {"id": "text", "workload": "mixed", "requests": 32, "required_successes": 32}
    ]
    config["objectives"] = config["objectives"][:1]
    config["objectives"][0].update(scenario="text", key="e2e")
    if balanced:
        config["objectives"][0].update(
            key="geomean_e2e_rate", unit="1/s", direction="maximize",
            bucket_regression_pct=dict.fromkeys(("S", "M", "P", "D", "X", "H1", "H2"), 10),
        )
    config["ranking"] = ["a"]
    config["commands"]["measure"][1] = "{protocol}/s4_client.py"
    for role in ("baseline", "candidate", "final"):
        config["sampling"][role]["repetitions"] = 2 if role == "baseline" else 1
    if builtin:
        del config["quality"], config["commands"]["quality"]
    return configure(
        config,
        {
            "profile": "mixed",
            "top_k": 5,
            "max_divergences": 0,
            "max_tv": 0.02,
            "mean_tv": 0.01,
            "max_mass_delta": 0.03,
            "regression_pct": 5,
            "noise_pct": [1] * 4,
            "phase": "A",
            "stop": "enforce",
            "slo_ms": {},
            "interval_ms": 0,
            "burst_gap_ms": 0,
            "concurrency": 2,
        },
    )


def repetitions(config, count):
    for role in ("baseline", "candidate", "final"):
        config["sampling"][role]["repetitions"] = count


def task_profile(campaign, waves, profile, business):
    config = configuration(builtin=False)
    del config["sampling"]["s4"]
    if not business:
        del config["commands"]["quality"], config["quality"]
    cases = _s4_matrix.matrix(profile)
    config["scenarios"][0].update(
        workload=profile, requests=len(cases), required_successes=len(cases),
    )
    config["objectives"][0]["bucket_regression_pct"] = {case.kind: 10 for case in cases}
    config["commands"]["measure"][1] = "{protocol}/s4_task_client.py"
    configure_task(config, profile)
    repetitions(config, waves)
    shutil.copy(Path(__file__).parents[1] / "fixtures/s4_task_client.py",
                campaign["repo"].parent / "protocol")
    return config


def start(campaign, config, *, module="scheduler.py", mixed=False):
    if sys.platform != "linux":
        pytest.skip("S4 service isolation requires Linux")
    repo = campaign["repo"]
    path = repo / module
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(repo / "engine.py", path)
    if mixed:
        loader = repo / "scheduler/loader/weights.py"
        loader.parent.mkdir(parents=True)
        loader.write_text("value = 1\n")
    included = "scheduler" if mixed else module
    subprocess.run(["git", "add", included], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "Add routed module"],
                   cwd=repo, check=True)
    campaign["module"] = path
    args = campaign["start"]
    args[args.index("engine.py")] = included
    args.append("--multistage")
    protocol = repo.parent / "protocol/protocol.py"
    protocol.write_text(protocol.read_text().replace("engine.py", module))
    shutil.copy(
        Path(__file__).parents[1] / "fixtures/s4_client.py", campaign["repo"].parent / "protocol"
    )
    campaign["config"].write_text(json.dumps(config))
    return begin(campaign)


def submit(campaign, *, a, quality=1, expected=0):
    config = {"version": "candidate", "a": a, "b": 100, "quality": quality}
    campaign["module"].write_text(f"CONFIG = {config!r}\n")
    return call(campaign, "round", "--candidate", campaign["repo"], "--hypothesis",
                "Test the routed candidate", expected=expected)


def test_s4_is_owned_by_multistage_and_pinned_with_the_executor():
    assert s4.mode(settings(), None) is None
    assert s4.mode(settings(), "multistage") == "task"
    with pytest.raises(ValueError, match="sampling.s4 matrix"):
        s4.mode(settings(), "multistage", new_campaign=True)
    assert s4.mode(configuration(), "multistage", new_campaign=True) == "matrix"
    conflict = configuration()
    conflict["sampling"]["s4_mode"] = "task"
    with pytest.raises(ValueError, match="Incompatible"):
        s4.mode(conflict, "multistage", new_campaign=True)
    for level in (None, "l0", "l1"):
        with pytest.raises(ValueError, match="multistage"):
            s4.mode(configuration(), level)
    sources = _runtime.source_files(Path(__file__).parents[2] / "src/inferrsi")
    assert "harness/executor/serving/s4.py" in sources


def test_ordinary_managed_preserves_legacy_sampling_extension(campaign):
    from tests.fixtures.service_reuse import submit as managed_submit

    config = settings()
    config["sampling"]["s4_mode"] = "task"
    campaign["config"].write_text(json.dumps(config))
    assert "s4_policy" not in begin(campaign)
    record = managed_submit(campaign, version="old", a=80)["latest_observation"]
    assert record["selected"] and "s4_mode" not in record["execution"]
    root = campaign["root"]
    plan = json.loads((root / "plan.json").read_text())
    for attempt in json.loads((root / "state.json").read_text())["attempts"]:
        assert evaluation_reason(root, plan, attempt) is None


def test_prepare_service_defaults_to_ordinary_and_rejects_retired_selector(campaign):
    repo = campaign["repo"]
    args = SimpleNamespace(
        evaluation_config=campaign["config"], repo=repo, protocol=repo.parent / "protocol",
        instructions=repo.parent / "TASK.md", include=["engine.py"], rounds=4,
    )
    with pytest.raises(ValueError, match="multistage=True"):
        executor.prepare_service(campaign["root"], SimpleNamespace(
            **vars(args), candidate_pre_check="multistage",
        ))
    assert "s4_policy" not in executor.prepare_service(campaign["root"], args)


@pytest.mark.parametrize("cold", ["initial", "formal", "changed_protocol", "dropped_lease"])
def test_stage_cannot_change_cold_operator_verification(campaign, cold):
    from tests.apps.test_staged_evaluation import configure as configure_stages

    configure_stages(campaign, limit=2, boundaries=(1,))
    campaign["start"].append("--multistage")
    for stage, path in [("initial", campaign["config"]),
                        ("formal", campaign["config"].parent / "protocol/formal.json")]:
        config = json.loads(path.read_text())
        config["sampling"]["s4_mode"] = "task"
        if cold in (stage, "changed_protocol", "dropped_lease"):
            config["verify_cold_operator"] = True
            if cold != "changed_protocol" or stage == "initial":
                config["protocol_id"] = "ascend-hotspot-cold-v2"
            if cold == "dropped_lease" and stage == "initial":
                config.update(cold_device_lease="0", box_zygote={"enabled": False},
                              box_resident={"enabled": False})
        path.write_text(json.dumps(config))
    with pytest.raises(SystemExit):
        call(campaign, "start")
    assert "cold operator S2" in campaign["capsys"].readouterr().err
    assert not campaign["root"].exists()


def test_multistage_reuses_the_task_contract_and_only_measures_once(campaign):
    config = settings()
    config["sampling"]["s4_mode"] = "task"
    start(campaign, config)
    record = submit(campaign, a=80)["latest_observation"]
    execution = record["execution"]
    assert execution["s4_mode"] == "task"
    assert record["selected"] and record["assessment"]["verdict"] == "PASS"
    assert [s["id"] for s in execution["steps"] if s["id"].startswith("measure-")] == [
        "measure-001", "measure-002",
    ]
    assert replay(campaign["root"], record["path"])["status"] == "verified"


def test_adaptive_matrix_replays_first_complete_prefix_and_retests_independently(campaign):
    config = configuration()
    config["sampling"].update(adaptive=True, ci_half_width_pct=10000)
    for role in ("baseline", "candidate", "final"):
        config["sampling"][role]["repetitions"] = 9
    status = start(campaign, config)
    assert status["s4_policy"] == {"initial": {
        "sampling": "adaptive", "ci_half_width_pct": 10000,
        "candidate": {"confidence": 0.9, "minimum_waves": 5},
    }}
    root = campaign["root"]
    record = submit(campaign, a=80)["latest_observation"]
    assert record["selected"]
    assert replay(root, record["path"])["status"] == "verified"
    call(campaign, "final", "--reason", "Repeat independent matrix")
    plan = json.loads((root / "plan.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    assert summary["s4_policy"] == plan["s4_policy"] == status["s4_policy"]
    attempts = json.loads((root / "state.json").read_text())["attempts"]
    assert [a["role"] for a in attempts] == ["baseline", "candidate", "final"]
    for attempt in attempts:
        execution = attempt["execution"]
        if attempt["role"] == "baseline":
            measured = json.loads((root / attempt["path"] / "execution/a1.json").read_text())[
                "measurements"
            ]
            second = json.loads(
                (root / attempt["path"] / "a2/execution/execution.json").read_text()
            )
            assert second["measurements"]["median_ci"]["n"] == 7
        else:
            measured = execution["measurements"]
        n = 5 if attempt["role"] == "candidate" else 7
        assert measured["median_ci"]["confidence"] == (0.9 if n == 5 else 0.95)
        assert measured["median_ci"]["converged"] and measured["median_ci"]["n"] == n
        assert measured["values"]["a"] == measured["median_ci"]["median"]
        waves = [s for s in execution["steps"] if s["id"].startswith("measure-")]
        assert len(waves) == n and all(w["result"]["s4"]["requests"] == 32 for w in waves)
        assert evaluation_reason(root, plan, attempt) is None
        if attempt["role"] == "baseline":
            execution["measurements"]["values"]["a"] += 1
        else:
            measured["median_ci"]["n"] -= 1
        assert evaluation_reason(root, plan, attempt) is not None


def test_missing_isolation_stops_before_baseline_dispatch(campaign, monkeypatch):
    from inferrsi.harness.executor import _private

    campaign["start"].append("--multistage")
    campaign["config"].write_text(json.dumps(configuration()))
    monkeypatch.setattr(_private, "command_prefix", lambda env: ())
    call(campaign, "start")
    view = call(campaign, "baseline", expected=2)
    record = view["latest_observation"]
    assert record["assessment"]["verdict"] == "INCONCLUSIVE"
    assert record["execution"]["failed_stage"] == "s4_isolation"
    assert all(step["status"] == "skipped" for step in record["execution"]["steps"])
    assert not (campaign["root"] / record["path"] / "service").exists()


def test_exhausted_matrix_budget_cannot_establish_a_reference(campaign):
    if sys.platform != "linux":
        pytest.skip("S4 service isolation requires Linux")
    config = configuration()
    config["sampling"].update(adaptive=True, ci_half_width_pct=1e-12)
    for role in ("baseline", "candidate", "final"):
        config["sampling"][role]["repetitions"] = 7
    campaign["start"].append("--multistage")
    shutil.copy(Path(__file__).parents[1] / "fixtures/s4_client.py",
                campaign["repo"].parent / "protocol")
    campaign["config"].write_text(json.dumps(config))
    call(campaign, "start")
    view = call(campaign, "baseline", expected=2)
    record = view["latest_observation"]
    assert record["assessment"]["verdict"] == "INCONCLUSIVE"
    execution = record["execution"]
    assert execution["failed_stage"] == "median_ci"
    assert execution["median_ci"]["n"] == 7 and not execution["median_ci"]["converged"]
    assert execution["measurements"] is None and view["best"] is None


@pytest.mark.parametrize("builtin,latency,verdict", [
    (True, 70, "FAIL"), (True, 71, "INCONCLUSIVE"), (False, 70, "INCONCLUSIVE"),
])
def test_exhausted_matrix_verifies_every_wave_and_respects_quality_authority(
    campaign, builtin, latency, verdict,
):
    config = configuration(builtin=builtin)
    config["sampling"].update(adaptive=True, ci_half_width_pct=75)
    config["sampling"]["s4"]["stop"] = "observe"
    for role in ("baseline", "candidate", "final"):
        config["sampling"][role]["repetitions"] = 7
    start(campaign, config)
    root = campaign["root"]
    view = submit(campaign, a=latency, expected=0 if verdict == "FAIL" else 2)
    record = view["latest_observation"]
    execution = record["execution"]
    assert record["assessment"]["verdict"] == verdict
    assert not record["selected"] and execution["measurements"] is None
    assert execution["failed_stage"] == "median_ci" and not execution["median_ci"]["converged"]
    if verdict == "FAIL":
        assert view["completed_rounds"] == 1
        assert record["assessment"]["reason"] == "quality_gate_not_met"
        assert execution["quality_score"] > 0
    else:
        assert view["completed_rounds"] == 0 and execution["quality_score"] is None
    assert replay(root, record["path"])["status"] == "verified"
    plan = json.loads((root / "plan.json").read_text())
    assert evaluation_reason(root, plan, record) is None
    steps = execution["steps"]
    last = next(s for s in steps if s["id"] == "measure-007")
    execution["steps"] = [s for s in steps if s is not last]
    assert evaluation_reason(root, plan, record) is not None
    execution["steps"] = steps
    execution["median_ci"]["n"] -= 1
    assert evaluation_reason(root, plan, record) is not None
    ledger = root / ".private/s4" / record["path"] / "execution/measure-004/s4.json"
    ledger.unlink()
    assert replay(root, record["path"])["status"] == "refused"


def test_s0_rejection_never_enters_s4(campaign):
    start(campaign, configuration())
    campaign["module"].write_text("def broken(:\n")
    record = call(campaign, "round", "--candidate", campaign["repo"], "--hypothesis",
                  "Reject a malformed candidate")["latest_observation"]
    assert record["pre_check"]["verdict"] == "FAIL"
    assert record["execution"]["status"] == "not_started"
    assert not (campaign["root"] / ".private/s4" / record["path"]).exists()


def test_s2_rejection_never_enters_s4(campaign, tmp_path, monkeypatch):
    from tests.harness.test_screening_replay import _install_device_probe_dispatch, _make_manifest

    manifest = _make_manifest(tmp_path)
    manifest.with_name("inputs.json").write_text(json.dumps({
        "model": "qwen2", "schema_version": 1, "graph_required": False,
        "entries": {"L1_B": "models/layer.py"},
    }))
    campaign["start"].extend(["--l1-probe-manifest", str(manifest)])
    config = configuration()
    config["conditions"]["model"] = "qwen2"
    start(campaign, config, module="models/layer.py")
    _install_device_probe_dispatch(monkeypatch, {
        "stage": "S2", "status": "failed", "device_executed": True, "precision_ok": False,
        "host": "passed",
    })
    record = submit(campaign, a=80)["latest_observation"]
    assert record["pre_check"]["verdict"] == "FAIL"
    assert record["execution"]["status"] == "not_started"
    assert not (campaign["root"] / ".private/s4" / record["path"]).exists()
    assert replay(campaign["root"], record["path"])["status"] == "verified"


@pytest.mark.parametrize("latency, verdict", [(80, "PASS"), (500, "FAIL"), (70, "FAIL")])
def test_s4_decides_performance_and_precision_without_s2_adapter(campaign, latency, verdict):
    baseline = start(campaign, configuration(), module="models/layer.py")
    result = submit(campaign, a=latency)
    record = result["latest_observation"]
    assert record["pre_check"]["verdict"] == "PASS"
    assert record["assessment"]["verdict"] == verdict
    execution = record["execution"]
    if latency == 500:
        assert execution["assessment"]["reason"] == "performance_gate_not_met"
        assert execution["measurements"] is not None and "s4_stop" not in execution
    elif latency == 70:
        assert execution["assessment"]["reason"] == "s4_early_stop"
        assert execution["s4_stop"]["trigger"]["reason"] == "precision"
    assert result["completed_rounds"] == 1
    assert record["selected"] is (verdict == "PASS")
    assert (result["best"] == baseline["best"]) is (verdict == "FAIL")
    assert replay(campaign["root"], record["path"])["status"] == "verified"


@pytest.mark.parametrize("complete", [True, False])
@pytest.mark.parametrize("task", [False, True])
def test_mixed_route_requires_separate_bound_task_evidence(campaign, complete, task):
    config = task_profile(campaign, 3, "mixed", False) if task else configuration()
    protocol = campaign["repo"].parent / "protocol"
    checks = {"L0_offline_sim": True, "cold_load_acceptance": True,
              "cold_load_allocation_recovery": complete}
    (protocol / "checks.py").write_text(
        "import json, os, sys\nfrom pathlib import Path\n"
        "binding = json.loads(Path(os.environ['INFERRSI_ATTEMPT_REQUEST']).read_text())\n"
        f"report = dict(status='completed', binding=binding, screening_checks={checks!r})\n"
        "Path(sys.argv[1]).write_text(json.dumps(report))\n"
    )
    config["commands"]["screening_checks"] = ["{python}", "{protocol}/checks.py", "{result}"]
    start(campaign, config, module="scheduler/policy.py", mixed=True)
    (campaign["repo"] / "scheduler/loader/weights.py").write_text("value = 2\n")
    record = submit(campaign, a=80, expected=0 if complete else 2)["latest_observation"]
    assert record["pre_check"]["verdict"] == "INCONCLUSIVE"
    assert record["assessment"]["verdict"] == ("PASS" if complete else "INCONCLUSIVE")
    assert record["selected"] is complete
    root = campaign["root"]
    assert replay(root, record["path"])["status"] == "verified"
    if complete:
        assert call(campaign, "status")["can_finalize"]
        path = root / record["path"] / "execution/screening_checks/result.json"
        evidence = json.loads(path.read_text())
        evidence["binding"]["run_id"] = "another-run"
        path.write_text(json.dumps(evidence))
        assert replay(root, record["path"])["status"] == "refused"
        status = call(campaign, "status")
        assert status["final_block_reason"] == "unverifiable_selected_screening"
        assert_round_blocked(campaign)
        final = call(campaign, "final", "--reason", "Check stale S2 evidence")["final"]
        assert final["assessment"]["verdict"] == "INCONCLUSIVE"
        assert not (root / final["path"] / "service").exists()


def test_matrix_replay_requires_decision_and_selection_even_if_both_copies_change(campaign):
    start(campaign, configuration())
    row = submit(campaign, a=70)["latest_observation"]
    root = campaign["root"]
    assert row["assessment"]["reason"] == "s4_early_stop"
    state_path = root / "state.json"
    saved = state_path.read_text()
    for field in ("s4_mode", "assessment", "selected", "best_after"):
        state = json.loads(saved)
        record = state["attempts"][-1]
        if field == "selected":
            record[field] = True
        elif field == "best_after":
            record[field] = None
        else:
            del record["execution"][field]
        state_path.write_text(json.dumps(state))
        (root / row["path"] / "observation.json").write_text(json.dumps(record))
        assert replay(root, row["path"])["status"] == "refused", field


def test_precision_stop_and_replay(campaign):
    baseline = start(campaign, configuration())
    result = submit(campaign, a=70)
    observed = result["latest_observation"]
    assert observed["pre_check"]["verdict"] == "PASS"
    assert observed["execution"]["s4_mode"] == "matrix"
    assert observed["assessment"]["reason"] == "s4_early_stop"
    assert result["best"] == baseline["best"]
    root = campaign["root"]
    assert json.loads((root / "state.json").read_text())["stagnation"]["consecutive"] == 0
    plan = json.loads((root / "plan.json").read_text())
    path = root / observed["path"]
    record = json.loads((path / "observation.json").read_text())
    assert evaluation_reason(root, plan, record) is None
    assert replay(root, observed["path"])["status"] == "verified"
    receipt = path / "execution/measure-001/result.json"
    doc = json.loads(receipt.read_text())
    assert 0 < doc["s4"]["requests"] < 32
    assert doc["s4"]["trigger"]["reason"] == "precision"
    assert doc["s4"]["trigger"]["position"] == 1
    assert doc["s4"]["stopped_ms"] >= doc["s4"]["trigger"]["time_ms"]
    assert "scenarios" not in doc
    process = receipt.with_name("execution.json")
    trial = json.loads(process.read_text())
    assert trial["cleanup_verified"] is True
    assert record["execution"]["client_cleanup_verified"] is True
    process.write_text(json.dumps({**trial, "cleanup_verified": False}))
    assert evaluation_reason(root, plan, record) == "unverifiable_evaluation_evidence"
    step = next(s for s in record["execution"]["steps"] if s["id"] == "measure-001")
    for key in ("cwd", "result_path"):
        step[key] = str(path / "other")
        process.write_text(json.dumps({**trial, key: step[key]}))
        assert evaluation_reason(root, plan, record) == "unverifiable_evaluation_evidence"
        step[key] = trial[key]
    process.write_text(json.dumps(trial))
    assert evaluation_reason(root, plan, record) is None
    doc["s4"]["requests"] += 1
    receipt.write_text(json.dumps(doc))
    assert evaluation_reason(root, plan, record) == "unverifiable_evaluation_evidence"
    assert replay(root, observed["path"])["status"] == "refused"


def assert_no_prefix_records(root):
    reviews = list((root / ".private/s4").rglob("review.json"))
    assert reviews
    retired = {
        "prefixes", "stable_tokens", "pilot_first_difference", "prefix", "confirmed_prefixes",
    }
    for path in reviews:
        assert retired.isdisjoint(json.loads(path.read_text())), path


def test_same_private_selection_for_all_repetitions_and_final(campaign):
    config = configuration()
    task = json.loads((Path(__file__).parents[2] / "trace/s4_vllm/task.json").read_text())
    configure_hardware(config, task)
    config["sampling"]["candidate"]["repetitions"] = 2
    start(campaign, config)
    observed = submit(campaign, a=80)["latest_observation"]
    assert observed["assessment"]["verdict"] == "PASS"
    final = call(campaign, "final", "--reason", "Confirm equivalence")["final"]
    assert final["assessment"]["verdict"] == "PASS"
    root = campaign["root"]
    assert_no_prefix_records(root)
    selections = []
    for receipt in root.glob("**/execution/measure-*/s4.json"):
        ledger = json.loads(receipt.read_text())
        assert ledger["binding"]["conditions"] == config["conditions"]
        assert ledger["binding"]["effective_config"] == config["conditions"]["effective_config"]
        selections.append(ledger["selected"])
        assert len(ledger["rows"]) == 32
        rows = {row["id"]: row for row in ledger["rows"]}
        for pair in ((20, 21), (28, 29)):
            assert max(rows[i]["first"] for i in pair) < min(rows[i]["last"] for i in pair)
        assert len([row for row in ledger["rows"] if "sample" in row]) == 21
        assert {row["top_k"] for row in ledger["rows"]} == {5}
    assert len(selections) == 7
    assert all(s == selections[0] for s in selections)
    assert not list(root.glob("**/*-context.json"))
    assert not list((root / observed["path"]).rglob("s4.json"))
    events = [
        json.loads(line)["stage"]
        for line in (root / observed["path"] / "events.jsonl").read_text().splitlines()
    ]
    assert events.count("measure") == 64
    assert "quality" not in events
    path = root / observed["path"]
    private = root / ".private/s4" / observed["path"]
    first = json.loads((private / "execution/measure-001/s4.json").read_text())
    second_path = private / "execution/measure-002/s4.json"
    second = json.loads(second_path.read_text())
    second["rows"][0]["request_id"] = first["rows"][0]["request_id"]
    second_path.write_text(json.dumps(second))
    plan = json.loads((root / "plan.json").read_text())
    record = json.loads((path / "observation.json").read_text())
    assert evaluation_reason(root, plan, record) == "unverifiable_evaluation_evidence"


def test_script_is_authoritative_in_both_directions(campaign):
    start(campaign, configuration(builtin=False))
    rejected = submit(campaign, a=80, quality=0)["latest_observation"]
    assert rejected["assessment"]["reason"] == "quality_gate_not_met"
    accepted = submit(campaign, a=70, quality=1)["latest_observation"]
    assert accepted["assessment"]["verdict"] == "PASS"
    stage = campaign["root"] / accepted["path"] / "execution"
    assert json.loads((stage / "quality/result.json").read_text())["quality"] == 1
    summary = json.loads((stage / "measure-001/result.json").read_text())["s4"]
    assert summary["complete"] and summary["violations"] and summary["trigger"] is None


def test_observe_keeps_full_matrix_and_rejects_at_quality(campaign):
    config = configuration()
    config["sampling"]["s4"]["stop"] = "observe"
    start(campaign, config)
    rejected = submit(campaign, a=70)["latest_observation"]
    assert rejected["assessment"]["reason"] == "quality_gate_not_met"
    stage = campaign["root"] / rejected["path"] / "execution"
    summary = json.loads((stage / "measure-001/result.json").read_text())["s4"]
    assert summary["complete"] and summary["trigger"]["reason"] == "precision"
    assert json.loads((stage / "quality/result.json").read_text())["violations"] > 0


@pytest.mark.parametrize("invalid", [60, 61])
def test_performance_observation_requires_full_measurement_and_quality(campaign, invalid):
    config = configuration()
    policy = config["sampling"]["s4"]
    for field in ("max_tv", "mean_tv", "max_mass_delta"):
        del policy[field]
    policy.update(top_k=0, token_only_reason="Synthetic endpoint without model scores")
    start(campaign, config)
    observed = submit(campaign, a=500)["latest_observation"]
    assert observed["assessment"]["reason"] == "performance_gate_not_met"
    execution = observed["execution"]
    assert execution["cleanup_verified"] and "s4_stop" not in execution
    assert execution["measurements"] is not None and execution["quality_score"] is not None
    assert set(execution["s4_review"]) == {"rates"}
    assert_no_prefix_records(campaign["root"])
    score = observed["assessment"]["performance"]["metrics"]["a"]
    assert score["parent_speedup"] < 1 and len(score["buckets"]) == 7
    assert not score["limits_passed"]
    path = campaign["root"] / observed["path"] / "execution/measure-001/result.json"
    summary = json.loads(path.read_text())["s4"]
    assert summary["performance_observation"]["boundary"] == 12
    assert summary["trigger"] is None and summary["stopped_ms"] is None
    assert summary["complete"] and not summary["interrupted"] and not summary["unsent"]
    assert summary["requests"] == 32 and summary["samples"] == 21
    assert replay(campaign["root"], observed["path"])["status"] == "verified"
    failed = submit(campaign, a=invalid, expected=2)["latest_observation"]
    assert failed["assessment"]["verdict"] == "INCONCLUSIVE"
    assert "s4_stop" not in failed["execution"]


def test_refresh_comparison_uses_the_new_initial_samples(campaign):
    start(campaign, configuration())
    previous = submit(campaign, a=80)["latest_observation"]
    changed = campaign["root"].parent / "conditions.json"
    changed.write_text(json.dumps({**previous["conditions"], "id": "next", "workload": "next"}))
    refresh = call(
        campaign, "refresh-references", "--reason", "Updated workload", "--conditions", changed
    )
    initial, parent = refresh["latest_observation"]["execution"]["references"]
    assert_no_prefix_records(campaign["root"])
    ledger = campaign["root"] / ".private/s4" / parent["path"]
    anchor = json.loads((ledger.parent / "execution/measure-001/s4.json").read_text())["anchor"]
    assert anchor == initial["binding"] and anchor != parent["binding"]
    diagnose(campaign)
    current = submit(campaign, a=70)["latest_observation"]
    assert current["assessment"]["reason"] == "s4_early_stop"
    root = campaign["root"]
    assert replay(root, previous["path"])["status"] == "verified"
    assert replay(root, current["path"])["status"] == "verified"
    original = (root / previous["initial"]["path"]).parent
    (original / "execution/measure-001/result.json").unlink()
    assert replay(root, previous["path"])["status"] == "refused"
    assert replay(root, current["path"])["status"] == "verified"


def test_staged_replay_uses_the_protocol_at_admission(campaign):
    from tests.apps.test_staged_evaluation import configure as configure_stages

    configure_stages(campaign, limit=2, boundaries=(1,))
    formal_path = campaign["config"].parent / "protocol/formal.json"
    formal = json.loads(formal_path.read_text())
    formal["sampling"]["s4_mode"] = "task"
    formal_path.write_text(json.dumps(formal))
    stages = json.loads(campaign["config"].read_text())["staged_evaluation"]
    status = start(campaign, {**configuration(), "staged_evaluation": stages})
    assert status["s4_policy"]["quick"] == {"sampling": "fixed"}
    early = submit(campaign, a=80)["latest_observation"]
    call(campaign, "refresh-references", "--next-stage", "--reason", "Start formal stage")
    diagnose(campaign)
    formal = submit(campaign, a=75)["latest_observation"]
    assert early["execution"]["s4_mode"] == "matrix"
    assert formal["execution"]["s4_mode"] == "task"
    root = campaign["root"]
    assert replay(root, early["path"])["status"] == "verified"
    assert replay(root, formal["path"])["status"] == "verified"
    (root / early["path"] / "execution/measure-001/result.json").unlink()
    assert replay(root, early["path"])["status"] == "refused"
    assert replay(root, formal["path"])["status"] == "verified"


def test_appended_matrix_replays_with_its_retained_protocol(campaign):
    from tests.apps.test_staged_evaluation import configure as configure_stages

    configure_stages(campaign, limit=3, boundaries=(1,))
    stages = json.loads(campaign["config"].read_text())["staged_evaluation"]
    protocol = campaign["config"].parent / "protocol"
    formal = {**configuration(), "protocol_id": "formal"}
    for role in ("baseline", "candidate", "final"):
        formal["sampling"][role]["repetitions"] = 9
    formal["sampling"].update(adaptive=True, ci_half_width_pct=10000)
    (protocol / "formal.json").write_text(json.dumps(formal))
    guard = {**configuration(balanced=False)["objectives"][0], "id": "guard", "gain": False}
    extra = {**formal, "protocol_id": "extra", "objectives": [*formal["objectives"], guard]}
    (protocol / "extra.json").write_text(json.dumps(extra))
    descriptor = campaign["config"].parent / "append.json"
    descriptor.write_text(json.dumps({
        "stage_id": "extra", "evaluation_config": "extra.json",
        "switch_timeout_seconds": 30, "first_round_timeout_seconds": 15,
    }))

    root = campaign["root"]
    start(campaign, {**configuration(), "staged_evaluation": stages})
    frozen = (root / "plan.json").read_bytes()
    submit(campaign, a=100)
    call(campaign, "refresh-references", "--next-stage", "--reason", "Enter formal stage")
    diagnose(campaign)
    selected = submit(campaign, a=80)["latest_observation"]
    assert selected["selected"]
    call(campaign, "refresh-references", "--stage-config", descriptor, "--reason", "Add guard")
    diagnose(campaign)
    record = submit(campaign, a=75)["latest_observation"]
    assert record["stage_id"] == "extra"
    measured = record["execution"]["measurements"]
    assert "guard" in measured["values"]
    assert measured["median_ci"]["target_pct"] == 10000 and measured["median_ci"]["n"] == 5
    assert (root / "plan.json").read_bytes() == frozen
    state = (root / "state.json").read_bytes()
    assert json.loads(state)["stage_transitions"][-1]["settings"] == extra
    assert replay(root, selected["path"])["status"] == "verified"
    assert replay(root, record["path"])["status"] == "verified"
    assert (root / "state.json").read_bytes() == state
