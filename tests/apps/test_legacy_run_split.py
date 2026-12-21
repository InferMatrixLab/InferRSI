# Acceptance for the old run/evaluate split: the removed Harness edges, the
# injected runner ports, Benchmark's own v0 rules, and the composed old entries.

import importlib
import importlib.util
import inspect
import json
import pickle
import subprocess
import sys
import time
from dataclasses import fields

import pytest

from inferrsi.apps.host import targets
from inferrsi.apps.legacy import evaluation as legacy_evaluation
from inferrsi.apps.legacy import reporting as legacy_reporting
from inferrsi.apps.legacy import run as legacy_run
from inferrsi.apps.storage import artifacts
from inferrsi.benchmark import legacy_run_v0, metrics, sampling
from inferrsi.contracts import RunSpec, claim
from inferrsi.harness.executor.trials.external import execute_trial
from inferrsi.harness.manager import run_experiment
from tests.repository._gate_policy_support import ROOT, _scan, _walk

# Harness reaches no Infra or Model module any more: #498 removed both packages.
PROCESS_DOMAIN: set[str] = set()


@pytest.fixture(scope="module")
def graph():
    # Every xdist worker collects this module, but only the graph checks need a scan.
    return _scan(ROOT, frozenset())


def _outside(graph, module: str, *prefixes: str) -> set[str]:
    return {name for name in graph.edges[module] if name.startswith(prefixes)}


def _reached(graph, module: str) -> set[str]:
    return set(_walk(module, graph.edges, lambda node: False)[0])


def test_moved_harness_modules_are_gone_without_shells(graph):
    for name in ("evaluation", "reporting", "runner", "scenarios.media"):
        assert f"inferrsi.harness.{name}" not in graph.trees
    assert importlib.util.find_spec("inferrsi.harness.runner") is None


def test_runner_and_external_lost_their_model_artifact_and_target_edges(graph):
    runner = "inferrsi.harness.manager._runner"
    external = "inferrsi.harness.executor.trials.external"
    assert _outside(graph, runner, "inferrsi.model", "inferrsi.infra") == set()
    assert _outside(graph, external, "inferrsi.model") == set()
    assert _outside(graph, external, "inferrsi.infra") <= PROCESS_DOMAIN
    assert _outside(graph, "inferrsi.harness.records.atomic_json", "inferrsi.") == {
        "inferrsi.harness", "inferrsi.harness.records",
    }
    # Transitively the old chain keeps only the process domain, and no new core.
    for module in (runner, external):
        reached = _reached(graph, module)
        assert {n for n in reached if n.startswith(("inferrsi.model", "inferrsi.infra"))} <= (
            PROCESS_DOMAIN
        )
        assert not {n for n in reached if n.startswith(
            ("inferrsi.benchmark", "inferrsi.apps", "inferrsi.knowledge"))}


def test_benchmark_rules_import_only_the_metric_contract(graph):
    # #498 slice 1 moved the metric contract into Benchmark.
    assert _outside(graph, "inferrsi.benchmark.legacy_run_v0", "inferrsi.") == {
        "inferrsi.benchmark", "inferrsi.benchmark.metrics",
    }
    assert _outside(graph, "inferrsi.benchmark.sampling", "inferrsi.") == {"inferrsi.benchmark"}
    # The v0 labels are Benchmark's own and equal the legacy vocabulary.
    assert {legacy_run_v0.PASS, legacy_run_v0.FAIL, legacy_run_v0.INCONCLUSIVE} == {
        verdict.value for verdict in claim.Verdict
    }


def test_runner_ports_are_all_injected():
    parameters = inspect.signature(run_experiment).parameters
    for name in ("execute", "snapshot", "assess", "report"):
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters[name].default is inspect.Parameter.empty


def test_runner_records_the_injected_assessment_without_judging(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    spec = RunSpec(
        repo=str(repo), baseline_command=("baseline",), candidate_command=("candidate",),
        validation_command=("validate",), repetitions=1, output_dir=str(tmp_path / "runs"),
        max_minutes=1,
    )
    received, reported = [], []

    def execute(command, cwd, trial_dir, deadline, metric_key):
        trial_dir.mkdir(parents=True)  # The real executor creates the trial directory.
        return {"status": "completed", "command": list(command), "metric_key": metric_key}

    def assess(baseline, candidate, validation, integrity, error):
        received.append((baseline, candidate, validation, integrity, error))
        return {"verdict": "ANY-LABEL", "note": "from the injected port"}

    run_dir = run_experiment(
        spec, {}, execute=execute,
        snapshot=lambda path, exclude: {"available": True, "snapshot_hash": "fixed"},
        assess=assess, report=reported.append,
    )
    (baseline, candidate, validation, integrity, error), = received
    assert [trial["command"] for trial in baseline + candidate] == [["baseline"], ["candidate"]]
    assert validation["metric_key"] is None and error is None
    assert integrity == {"verified": True, "reason": "Git source snapshots unchanged",
                         "command_checks": 3}
    assert json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8")) == {
        "verdict": "ANY-LABEL", "note": "from the injected port",
    }
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert (status["state"], status["verdict"]) == ("completed", "ANY-LABEL")
    assert reported == [run_dir]


def _result_command(document: object) -> tuple[str, ...]:
    code = "import sys; open(sys.argv[1], 'w', encoding='utf-8').write(sys.argv[2])"
    return (sys.executable, "-c", code, "{result}", json.dumps(document))


def test_harness_trial_needs_the_callers_metric_validation(tmp_path):
    trial = tmp_path / "trial"
    with pytest.raises(TypeError, match="metric validation"):
        execute_trial(_result_command({}), tmp_path, trial, time.monotonic() + 30, "metrics.x")
    assert not trial.exists()  # Refused before any process started.


def test_harness_trial_records_what_the_injected_validation_returns(tmp_path):
    seen = []

    def accept(document, key):
        seen.append((document, key))
        return 7.5

    def reject(document, key):
        raise ValueError("outside the contract")

    command, deadline = _result_command({"raw": 3}), time.monotonic() + 60
    accepted = execute_trial(command, tmp_path, tmp_path / "a", deadline, "raw", metric=accept)
    rejected = execute_trial(command, tmp_path, tmp_path / "b", deadline, "raw", metric=reject)
    unread = execute_trial(command, tmp_path, tmp_path / "c", deadline, None)
    assert seen == [({"raw": 3}, "raw")]
    assert (accepted["metric"], accepted["metric_error"]) == (7.5, None)
    assert (rejected["metric"], rejected["metric_error"]) == (None, "outside the contract")
    assert (unread["metric"], unread["metric_error"]) == (None, None)
    for name, record in (("a", accepted), ("b", rejected), ("c", unread)):
        assert json.loads((tmp_path / name / "execution.json").read_text("utf-8")) == record


def test_sampling_sha256_matches_the_apps_hasher(tmp_path):
    path = tmp_path / "artifact.bin"
    path.write_bytes(b"inferrsi-b01-sampling-pin")
    assert sampling._sha256(path) == artifacts.sha256(path)


def _trials(value: float) -> list[dict]:
    return [{"status": "completed", "metric": value}]


def test_old_evaluate_entry_converts_the_spec_and_returns_the_benchmark_result():
    spec = RunSpec(repo=".", repetitions=1, metric_key="m.latency", metric_unit="s",
                   comparison_scope="scope", direction="maximize", min_improvement_pct=5.0,
                   required_trial_checks=("evidence.closed",))
    rules = legacy_evaluation.run_rules(spec)
    assert {field.name: getattr(rules, field.name) for field in fields(rules)} == {
        "repetitions": 1, "required_trial_checks": ("evidence.closed",),
        "metric_key": "m.latency", "metric_unit": "s", "comparison_scope": "scope",
        "direction": "maximize", "min_improvement_pct": 5.0,
    }
    arguments = (_trials(100), _trials(120), {"status": "completed"}, {"verified": True})
    assert legacy_evaluation.evaluate(spec, *arguments) == legacy_run_v0.evaluate(
        rules, *arguments
    )


def test_run_error_is_missing_evidence_listed_last():
    rules = legacy_evaluation.run_rules(RunSpec(repo=".", repetitions=1))
    arguments = (_trials(100), _trials(80), {"status": "completed"}, {"verified": True})
    assert legacy_run_v0.evaluate(rules, *arguments)["verdict"] == "PASS"
    assert legacy_run_v0.evaluate(rules, *arguments, run_error="")["verdict"] == "PASS"
    stopped = legacy_run_v0.evaluate(rules, *arguments, run_error="executor unavailable")
    assert (stopped["verdict"], stopped["reasons"]) == ("INCONCLUSIVE", ["executor unavailable"])
    regressed = legacy_run_v0.evaluate(
        rules, _trials(100), _trials(120), {"status": "completed"}, {"verified": True},
        run_error="interrupted by user",
    )
    assert regressed["verdict"] == "INCONCLUSIVE"
    assert "measured gain" in regressed["reasons"][0]
    assert regressed["reasons"][-1] == "interrupted by user"


def test_trial_metric_applies_the_contract_to_any_reader():
    assert legacy_run_v0.trial_metric({"metrics": {"latency_ms": 5}}, "metrics.latency_ms") == 5.0
    assert legacy_run_v0.trial_metric({}, "k", reader=lambda document, key: 2) == 2.0
    with pytest.raises(ValueError, match="finite and positive"):
        legacy_run_v0.trial_metric({}, "k", reader=lambda document, key: 0.0)


@pytest.mark.parametrize("direction", ["min", "max", "", None, ["minimize"]])
def test_run_rules_reject_unknown_direction(direction):
    with pytest.raises(ValueError, match="direction"):
        legacy_run_v0.RunRules(
            repetitions=1, required_trial_checks=(), metric_key="metrics.latency_ms",
            metric_unit="ms", comparison_scope="scope", direction=direction,
            min_improvement_pct=0.0,
        )


@pytest.mark.parametrize("repetitions", [0, -1, True, False, 1.5, "1"])
def test_run_rules_reject_invalid_repetitions(repetitions):
    with pytest.raises(ValueError, match="repetitions"):
        legacy_run_v0.RunRules(
            repetitions=repetitions, required_trial_checks=(), metric_key="metrics.latency_ms",
            metric_unit="ms", comparison_scope="scope", direction="minimize",
            min_improvement_pct=0.0,
        )


@pytest.mark.parametrize(
    "threshold", [float("nan"), float("inf"), float("-inf"), -0.1, True, False, 10**400, "5"],
)
def test_run_rules_reject_invalid_min_improvement_pct(threshold):
    with pytest.raises(ValueError, match="min_improvement_pct"):
        legacy_run_v0.RunRules(
            repetitions=1, required_trial_checks=(), metric_key="metrics.latency_ms",
            metric_unit="ms", comparison_scope="scope", direction="minimize",
            min_improvement_pct=threshold,
        )


@pytest.mark.parametrize(
    "bad_metric", [0.0, -10.0, 10**400, -10**400, float("nan"), float("inf"), True, "10"],
)
def test_evaluate_and_summary_exclude_invalid_raw_metrics(bad_metric):
    rules = legacy_evaluation.run_rules(RunSpec(repo=".", repetitions=1))
    assert legacy_run_v0.summary([{"status": "completed", "metric": bad_metric}]) is None
    mixed = legacy_run_v0.summary([
        {"status": "completed", "metric": 100.0},
        {"status": "completed", "metric": bad_metric},
    ])
    assert mixed["values"] == [100.0] and mixed["excluded_trials"] == 1

    bad_candidate = legacy_run_v0.evaluate(
        rules, _trials(100.0), _trials(bad_metric), {"status": "completed"}, {"verified": True}
    )
    assert bad_candidate["verdict"] == "INCONCLUSIVE"
    assert bad_candidate["candidate"] is None
    assert bad_candidate["improvement_pct"] is None
    assert any("candidate trial 1:" in reason for reason in bad_candidate["reasons"])

    bad_baseline = legacy_run_v0.evaluate(
        rules, _trials(bad_metric), _trials(80.0), {"status": "completed"}, {"verified": True}
    )
    assert bad_baseline["verdict"] == "INCONCLUSIVE"
    assert bad_baseline["baseline"] is None
    assert bad_baseline["improvement_pct"] is None
    assert any("baseline trial 1:" in reason for reason in bad_baseline["reasons"])


def test_negative_metrics_cannot_invert_sign_and_valid_rules_still_pass_or_fail():
    min_rules = legacy_evaluation.run_rules(
        RunSpec(repo=".", repetitions=1, direction="minimize", min_improvement_pct=15.0)
    )
    neg = legacy_run_v0.evaluate(
        min_rules, _trials(-10.0), _trials(-5.0), {"status": "completed"}, {"verified": True}
    )
    assert neg["verdict"] == "INCONCLUSIVE"
    assert neg["improvement_pct"] is None

    min_pass = legacy_run_v0.evaluate(
        min_rules, _trials(100.0), _trials(80.0), {"status": "completed"}, {"verified": True}
    )
    assert min_pass["verdict"] == "PASS"
    assert min_pass["improvement_pct"] == pytest.approx(20.0)

    max_rules = legacy_evaluation.run_rules(
        RunSpec(repo=".", repetitions=1, direction="maximize", min_improvement_pct=15.0)
    )
    max_pass = legacy_run_v0.evaluate(
        max_rules, _trials(100.0), _trials(120.0), {"status": "completed"}, {"verified": True}
    )
    assert max_pass["verdict"] == "PASS"
    assert max_pass["improvement_pct"] == pytest.approx(20.0)

    max_fail = legacy_run_v0.evaluate(
        max_rules, _trials(100.0), _trials(110.0), {"status": "completed"}, {"verified": True}
    )
    assert max_fail["verdict"] == "FAIL"
    assert max_fail["improvement_pct"] == pytest.approx(10.0)


@pytest.mark.parametrize(
    "bad_metric", [0.0, -10.0, float("nan"), float("inf"), 10**400, True],
)
def test_mixed_batch_with_invalid_metric_returns_inconclusive_never_pass(bad_metric):
    rules = legacy_evaluation.run_rules(
        RunSpec(repo=".", repetitions=3, direction="minimize", min_improvement_pct=15.0)
    )
    mixed_candidate = legacy_run_v0.evaluate(
        rules,
        [{"status": "completed", "metric": value} for value in (100.0, 100.0, 100.0)],
        [{"status": "completed", "metric": value} for value in (50.0, 50.0, bad_metric)],
        {"status": "completed"},
        {"verified": True},
    )
    assert mixed_candidate["verdict"] == "INCONCLUSIVE"
    assert mixed_candidate["improvement_pct"] is None
    assert mixed_candidate["candidate"]["values"] == [50.0, 50.0]
    assert mixed_candidate["candidate"]["excluded_trials"] == 1
    assert any("candidate trial 3:" in reason for reason in mixed_candidate["reasons"])

    mixed_baseline = legacy_run_v0.evaluate(
        rules,
        [{"status": "completed", "metric": value} for value in (100.0, 100.0, bad_metric)],
        [{"status": "completed", "metric": value} for value in (50.0, 50.0, 50.0)],
        {"status": "completed"},
        {"verified": True},
    )
    assert mixed_baseline["verdict"] == "INCONCLUSIVE"
    assert mixed_baseline["improvement_pct"] is None
    assert mixed_baseline["baseline"]["values"] == [100.0, 100.0]
    assert mixed_baseline["baseline"]["excluded_trials"] == 1
    assert any("baseline trial 3:" in reason for reason in mixed_baseline["reasons"])


@pytest.mark.parametrize("name", ["evaluation", "execution", "reporting"])
def test_retired_root_entries_no_longer_import(name):
    # #412 R1 deleted the three root forwarders with no alias behind them.
    retired = f"inferrsi.{name}"
    assert importlib.util.find_spec(retired) is None
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(retired)
    assert retired not in sys.modules
    assert not hasattr(sys.modules["inferrsi"], name)


def test_legacy_run_v0_summary_is_public_and_has_no_private_alias():
    with pytest.raises(ImportError):
        from inferrsi.benchmark.legacy_run_v0 import _summary  # noqa: F401


def test_canonical_entries_hold_the_objects_the_root_entries_forwarded():
    assert legacy_evaluation._summary is legacy_run_v0.summary
    assert legacy_evaluation.read_metric is metrics.read_metric
    assert legacy_evaluation.evaluate.__module__ == "inferrsi.apps.legacy.evaluation"
    assert legacy_reporting.write_report.__module__ == "inferrsi.apps.legacy.reporting"
    assert legacy_run.execute_trial.__module__ == "inferrsi.apps.legacy.run"
    assert legacy_run.repository_identity is targets.repository_identity
    assert legacy_run.write_report is legacy_reporting.write_report
    # The two-argument entry that root ``execution`` defined is this one function now.
    assert legacy_run.run_experiment.__module__ == "inferrsi.apps.legacy.run"
    parameters = inspect.signature(legacy_run.run_experiment).parameters
    assert list(parameters) == ["spec", "environment", "execute", "snapshot"]
    for port in ("execute", "snapshot"):
        assert parameters[port].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters[port].default is None
    # A pickle that names the retired entry no longer loads; the canonical one does.
    with pytest.raises(ModuleNotFoundError):
        pickle.loads(b"cinferrsi.execution\nrun_experiment\n.")
    assert pickle.loads(pickle.dumps(legacy_run.run_experiment)) is legacy_run.run_experiment


def _port_spec(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    return RunSpec(
        repo=str(repo), baseline_command=("baseline",), candidate_command=("candidate",),
        repetitions=1, output_dir=str(tmp_path / "runs"), max_minutes=1,
    )


def test_two_argument_run_reads_both_ports_from_the_module_on_each_call(tmp_path, monkeypatch):
    # The retired root entry looked up its executor and snapshot when it was called.
    # The canonical entry keeps that: replacing either name here changes the next run.
    calls = []

    def execute(command, cwd, trial_dir, deadline, metric_key):
        trial_dir.mkdir(parents=True)
        calls.append(("execute", tuple(command)))
        return {"status": "completed", "command": list(command), "metric": 1.0}

    def snapshot(path, exclude=None):
        calls.append(("snapshot", str(path)))
        return {"available": True, "snapshot_hash": "fixed"}

    monkeypatch.setattr(legacy_run, "execute_trial", execute)
    monkeypatch.setattr(legacy_run, "repository_identity", snapshot)
    monkeypatch.setattr(legacy_run, "write_report", lambda run_dir: None)
    run_dir = legacy_run.run_experiment(_port_spec(tmp_path), {"backend": "cpu"})
    assert [call for call in calls if call[0] == "execute"] == [
        ("execute", ("baseline",)), ("execute", ("candidate",)),
    ]
    assert [call for call in calls if call[0] == "snapshot"]
    assert json.loads((run_dir / "status.json").read_text(encoding="utf-8"))["state"] == (
        "completed"
    )


def test_an_explicit_port_wins_over_the_module_name(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the module-level port must not run when one is passed")

    seen = []

    def execute(command, cwd, trial_dir, deadline, metric_key):
        trial_dir.mkdir(parents=True)
        seen.append(tuple(command))
        return {"status": "completed", "command": list(command), "metric": 1.0}

    monkeypatch.setattr(legacy_run, "execute_trial", forbidden)
    monkeypatch.setattr(legacy_run, "repository_identity", forbidden)
    monkeypatch.setattr(legacy_run, "write_report", lambda run_dir: None)
    legacy_run.run_experiment(
        _port_spec(tmp_path), {}, execute=execute,
        snapshot=lambda path, exclude=None: {"available": True, "snapshot_hash": "fixed"},
    )
    assert seen == [("baseline",), ("candidate",)]


def test_a_failing_module_level_executor_is_recorded_not_swallowed(tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("executor unavailable")

    monkeypatch.setattr(legacy_run, "execute_trial", unavailable)
    monkeypatch.setattr(
        legacy_run, "repository_identity",
        lambda path, exclude=None: {"available": True, "snapshot_hash": "fixed"},
    )
    run_dir = legacy_run.run_experiment(_port_spec(tmp_path), {"backend": "cpu"})
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    evaluation = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert evaluation["verdict"] == "INCONCLUSIVE"
    assert "executor unavailable" in evaluation["reasons"]


def test_cli_import_loads_no_benchmark_and_no_old_run_composition():
    # Only the `run` command loads the old run and its Benchmark gates.
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import inferrsi.apps.cli; "
        "print(sorted(name for name in sys.modules if name.startswith(('inferrsi.benchmark', "
        "'inferrsi.execution', 'inferrsi.evaluation', 'inferrsi.reporting', "
        "'inferrsi.inspection', 'inferrsi.apps.legacy.run', "
        "'inferrsi.apps.legacy.evaluation'))))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(ROOT.parent)], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"
