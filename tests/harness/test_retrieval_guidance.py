from __future__ import annotations

import ast
import json
import shlex
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.harness import evaluator, executor, manager
from inferrsi.harness.executor import service_revision
from inferrsi.harness.executor.candidates import identity, retain
from inferrsi.harness.manager import _retrieval_guidance, _service_search, _state
from inferrsi.harness.manager._retrieval_guidance import (
    DEFAULT_STALL_THRESHOLD,
    SettledRound,
    build_retrieval_guidance,
    count_stalled_rounds,
)
from inferrsi.harness.records import artifact_primitives, evidence, knowledge_capture, service_io
from inferrsi.harness.records.atomic_json import atomic_write_json
from inferrsi.knowledge import knowledge_find, knowledge_operations
from inferrsi.knowledge.ranking_policy import managed_ranking_policy


def _write_review(path: Path, context: dict, measurements: dict, targets: dict) -> Path:
    receipt = path.with_suffix(".calibration.json")
    receipt.write_text(
        json.dumps({"context": context, "objectives": measurements}),
        encoding="utf-8",
    )
    goals = {
        key: {"source": "derived", "target_reference": "Synthetic protocol", "target": value}
        for key, value in targets.items()
    }
    path.write_text(
        json.dumps({"calibration": receipt.name, "objectives": goals}),
        encoding="utf-8",
    )
    return path


def _one_shot_start_request(**kwargs) -> manager.StartProjectSession:
    request = manager.StartProjectSession(**kwargs, device_scope="synthetic CPU")
    context = {
        "scope": request.scope,
        "device_scope": request.device_scope,
        "baseline_snapshot": identity(request.repo, request.include),
        "protocol_files": {
            p.relative_to(request.protocol).as_posix(): artifact_primitives.sha256(p)
            for p in request.protocol.rglob("*")
            if p.is_file()
        },
        "comparison": request.comparison
        or ("abba" if request.evaluation_mode == "abba" else "reference_then_candidate"),
        "decision": request.decision,
        "measure_command": shlex.split(request.measure_command),
        "quality_command": shlex.split(request.quality_command),
        "quality_benchmark": request.quality_benchmark,
        "quality_key": request.quality_key,
        "python": request.python,
        "evaluation_prefix": shlex.split(request.evaluation_prefix),
        "repetitions": request.repetitions,
        "warmups": request.warmups,
    }
    calibration = {
        "metric": request.metric_key,
        "direction": request.direction,
        "unit": request.metric_unit,
        "threshold_type": "relative_percent",
        "method": "workload_measurement",
        "baseline_samples": [10, 10],
        "attainable_value": 20 if request.direction == "maximize" else 5,
        "calibration_evidence": "Synthetic controls return fixed metric values.",
    }
    review = _write_review(
        request.session.with_suffix(".review.json"),
        context,
        {request.metric_key: calibration},
        {request.metric_key: request.min_improvement_pct},
    )
    return replace(request, target_review=review)


def _service_review_path(
    root: Path,
    conditions: dict,
    revision: str,
    config: dict,
    protocol: Path,
    *,
    python: str,
    evaluation_prefix: list[str],
) -> Path:
    objectives = [obj for obj in config["objectives"] if obj["gain"]]
    measurements = {
        obj["id"]: {
            "metric": obj["key"],
            "direction": obj["direction"],
            "unit": obj["unit"],
            "threshold_type": obj["threshold_type"],
            "method": "workload_measurement",
            "baseline_samples": [100, 100],
            "attainable_value": 90,
            "calibration_evidence": "Synthetic controls return fixed metric values.",
            "aggregate": obj["aggregate"],
            "scenario": obj["scenario"],
        }
        for obj in objectives
    }
    context = {
        "conditions": conditions,
        "baseline_revision": revision,
        "scenarios": config["scenarios"],
        "python": python,
        "evaluation_prefix": evaluation_prefix,
        **{key: config[key] for key in ("protocol_id", "commands", "sampling", "quality")},
    }
    snapshot = root.with_suffix(".review.calibration.json.protocol")
    if snapshot.exists():
        shutil.rmtree(snapshot)
    shutil.copytree(protocol, snapshot)
    return _write_review(
        root.with_suffix(".review.json"),
        context,
        measurements,
        {obj["id"]: obj["gain_threshold"] for obj in objectives},
    )


def _has_key(value: object, target: str) -> bool:
    if isinstance(value, dict):
        return target in value or any(_has_key(child, target) for child in value.values())
    if isinstance(value, list):
        return any(_has_key(child, target) for child in value)
    return False


def _assert_no_persisted_guidance(root: Path) -> None:
    names = {"plan.json", "state.json", "summary.json", "campaign.json", "observation.json"}
    checked = 0
    for path in root.rglob("*.json"):
        if path.name not in names:
            continue
        checked += 1
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert not _has_key(doc, "retrieval_guidance"), f"{path} persisted retrieval_guidance"
    assert checked >= 3


@pytest.fixture
def one_shot_harness(tmp_path: Path):
    repo, protocol, root = (tmp_path / name for name in ("source", "protocol", "campaign"))
    repo.mkdir()
    protocol.mkdir()
    instructions = tmp_path / "TASK.md"
    instructions.write_text("Synthetic CPU evaluation", encoding="utf-8")
    guard_metric = tmp_path / "probe.json"
    guard_metric.write_text('{"status":"completed","metric":10,"unit":"ms"}', encoding="utf-8")
    (protocol / "evaluate.py").write_text(
        f"""
import json, sys
from pathlib import Path

mode, supplied_source, result = sys.argv[1:]
source = Path(supplied_source)
exec((source / 'check.py').read_text(encoding='utf-8'), {{}})
data = json.loads((source / 'engine.json').read_text(encoding='utf-8'))
if mode == 'quality' and data.get('fail_exec'):
    raise SystemExit(1)
if mode == 'short':
    out = json.loads(Path({str(guard_metric)!r}).read_text(encoding='utf-8'))
elif mode == 'quality':
    out = {{'correct': data.get('correct', True), 'dataset': 'fixture'}}
else:
    out = {{key: value for key, value in data.items() if key != 'fail_exec'}}
Path(result).write_text(json.dumps(out), encoding='utf-8')
""",
        encoding="utf-8",
    )
    evidence_file = tmp_path / "bottleneck.txt"
    evidence_file.write_text(
        "Synthetic measurement identified one fixed operation bottleneck.",
        encoding="utf-8",
    )

    def write_source(name: str, metric: float | None, *, syntax_ok: bool = True, **fields) -> None:
        (repo / "check.py").write_text(
            "OK = True\n" if syntax_ok else "def broken(:\n",
            encoding="utf-8",
        )
        payload = {"name": name, **fields}
        if metric is not None:
            payload["metric"] = metric
        (repo / "engine.json").write_text(json.dumps(payload), encoding="utf-8")

    def run(request_cls, **options):
        external_knowledge = options.pop("external_knowledge", None)
        return manager.run_session(
            request_cls(session=root, **options),
            ranking_policy_for=managed_ranking_policy,
            assess_packaged=None,
            external_knowledge=external_knowledge,
        )

    def start(*, abba: bool = False, guard: dict | None = None, **overrides):
        common = '"{python}" "{protocol}/evaluate.py"'
        external_knowledge = overrides.pop("external_knowledge", None)
        options = dict(
            repo=repo,
            include=["engine.json", "check.py"],
            protocol=protocol,
            instructions=instructions,
            rounds=10,
            max_minutes=3,
            evaluation_timeout_seconds=20,
            condition="synthetic-cpu",
            measure_command=common + ' measure "{candidate}" "{result}"',
            quality_command=common + ' quality "{candidate}" "{result}"',
            metric_key="metric",
            metric_unit="items/second",
            quality_benchmark="fixture",
            quality_key="correct",
            scope="cpu",
            direction="maximize",
            min_improvement_pct=5,
            repetitions=2 if abba else 1,
            warmups=0,
        )
        if abba:
            options["comparison"] = "abba"
        else:
            options["reference_guard"] = (
                guard if guard is not None else {"max_age_seconds": 120}
            )
        options.update(overrides)
        request = _one_shot_start_request(session=root, **options)
        return manager.run_session(
            request,
            ranking_policy_for=managed_ranking_policy,
            assess_packaged=None,
            external_knowledge=external_knowledge,
        )

    def diagnose(label: str = "Measured operation"):
        return run(manager.DiagnoseSession, bottleneck=label, evidence=evidence_file)

    def submit(
        name: str,
        metric: float | None,
        *,
        correct: bool = True,
        syntax_ok: bool = True,
        fail_exec: bool = False,
        **options,
    ):
        write_source(name, metric, syntax_ok=syntax_ok, correct=correct, fail_exec=fail_exec)
        return run(manager.EvaluateSessionRound, candidate=repo, hypothesis=name, **options)

    write_source("baseline", 10)
    return SimpleNamespace(
        root=root,
        repo=repo,
        guard_metric=guard_metric,
        start=start,
        run=run,
        diagnose=diagnose,
        submit=submit,
    )


def _service_settings() -> dict:
    return {
        "schema_version": 1,
        "protocol_id": "synthetic-service-control",
        "conditions": {
            "id": "c0",
            "workload": "synthetic",
            "model": "synthetic",
            "precision": "integers",
            "topology": "one-cpu-process",
            "runtime": "stdlib",
            "timing_scope": "synthetic-value",
            "effective_config": {"mode": "fixture"},
        },
        "commands": {
            name: [
                "{python}",
                "{protocol}/protocol.py",
                name,
                "{candidate}",
                "{service_receipt}",
                "{result}",
            ]
            for name in (
                "precheck",
                "service",
                "ready",
                "warmup",
                "measure",
                "quality",
                "profile",
                "stop",
            )
        },
        "sampling": {
            "stage_timeout_seconds": 8,
            **{
                role: {"repetitions": 2, "warmups": 1}
                for role in ("baseline", "candidate", "final")
            },
        },
        "scenarios": [
            {"id": name, "workload": "synthetic-" + name, "requests": 2, "required_successes": 2}
            for name in ("a", "b")
        ],
        "objectives": [
            {
                "id": name,
                "scenario": name,
                "key": "latency",
                "unit": "ms",
                "domain": {"min": 0, "max": 10000},
                "direction": "minimize",
                "aggregate": "median",
                "threshold_type": "relative_percent",
                "gain": True,
                "gain_threshold": 4,
                "parent_regression_limit": 3,
                "cumulative_regression_limit": 3,
            }
            for name in ("a", "b")
        ],
        "ranking": ["a", "b"],
        "quality": {
            "mode": "absolute",
            "dataset": "synthetic",
            "scorer": "exact-v1",
            "unit": "points",
            "samples": 2,
            "key": "quality",
            "direction": "maximize",
            "threshold": 1,
        },
        "stagnation": {"rounds": 2, "action": "advisory"},
    }


def _git_commit(repo: Path, *, syntax_ok: bool = True, **changes) -> None:
    config = {"version": "baseline", "a": 100, "b": 100, "quality": 1, **changes}
    body = "CONFIG = " + repr(config) + "\n" if syntax_ok else "def broken(:\n"
    (repo / "engine.py").write_text(body, encoding="utf-8")
    for args in (
        ("add", "engine.py"),
        (
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "Synthetic version",
        ),
    ):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def service_harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo, protocol, root = (tmp_path / name for name in ("repo", "protocol", "service-campaign"))
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    _git_commit(repo)
    protocol.mkdir()
    (protocol / "protocol.py").write_text("PROTOCOL = True\n", encoding="utf-8")
    instructions = tmp_path / "TASK.md"
    instructions.write_text("Synthetic service evaluation", encoding="utf-8")
    config = _service_settings()
    config_path = tmp_path / "evaluation.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    evidence_file = tmp_path / "bottleneck.txt"
    evidence_file.write_text("Synthetic service bottleneck measurement.", encoding="utf-8")
    behaviors: list[dict] = []

    def fake_execute_service_attempt(
        session_root: Path,
        directory: Path,
        plan: dict,
        pending: dict,
        deadline: float,
        *,
        final_baseline=None,
    ) -> dict:
        settings = plan["evaluation_settings"]
        behavior = behaviors.pop(0) if behaviors else {}
        mode = behavior.get("mode", "measured")
        a_val = behavior.get("a", 100)
        b_val = behavior.get("b", 100)
        quality_val = behavior.get("quality", 1)
        binding = {
            "attempt_id": pending["attempt_id"],
            "revision": pending["revision"],
            "conditions": pending["conditions"],
            "effective_config": pending["conditions"]["effective_config"],
            "reference_epoch": pending["reference_epoch"],
            "service_id": "svc-" + pending["attempt_id"],
            "run_id": "run-" + pending["attempt_id"],
        }
        source = (directory / "candidate").resolve()
        if not source.exists():
            retain(repo, source, ["engine.py"], fingerprint=False)
        atomic_write_json(directory / "request.json", binding)
        atomic_write_json(
            directory / "effective-config.json",
            pending["conditions"]["effective_config"],
        )
        (directory / "service").mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            directory / "service/owner.json",
            {
                **binding,
                "cwd": str(source),
                "domain_empty": True,
                "returncode": 0,
                "pid": 4242,
            },
        )
        for sub in (
            "precheck",
            "ready",
            "warmup-001",
            "measure-001",
            "measure-002",
            "quality",
            "stop",
        ):
            (directory / "execution" / sub).mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            directory / "execution/stop/result.json",
            {"binding": binding, "cleanup_complete": True},
        )
        if mode == "precheck_fail":
            precheck_doc = {"status": "completed", "passed": False}
            atomic_write_json(directory / "execution/precheck/result.json", precheck_doc)
            record = {
                "schema_version": 1,
                "attempt_id": pending["attempt_id"],
                "binding": binding,
                "status": "completed",
                "steps": [{"id": "precheck", "status": "completed", "result": precheck_doc}],
                "assessment": evaluator.service_assessment("FAIL", "functional_check_rejected"),
                "cleanup_verified": True,
                "measurements": None,
                "quality_score": None,
                "profile": None,
                "elapsed_seconds": 0.01,
            }
            atomic_write_json(directory / "execution/execution.json", record)
            return record
        if mode == "inconclusive":
            record = {
                "schema_version": 1,
                "attempt_id": pending["attempt_id"],
                "binding": binding,
                "status": "completed",
                "steps": [{"id": "measure-001", "status": "failed", "reason": "transient"}],
                "failed_stage": "measure-001",
                "assessment": evaluator.service_assessment(
                    "INCONCLUSIVE",
                    "measurement_incomplete",
                    failed_stage="measure-001",
                ),
                "cleanup_verified": True,
                "measurements": None,
                "quality_score": None,
                "profile": None,
                "elapsed_seconds": 0.01,
            }
            atomic_write_json(directory / "execution/execution.json", record)
            return record
        if mode == "interrupted_before_checkpoint":
            running_record = {
                "schema_version": 1,
                "attempt_id": pending["attempt_id"],
                "binding": binding,
                "status": "running",
                "steps": [{"id": "measure-001", "status": "running"}],
                "assessment": None,
                "cleanup_verified": True,
            }
            atomic_write_json(directory / "execution/execution.json", running_record)
            raise KeyboardInterrupt
        precheck_doc = {"status": "completed", "passed": True}
        atomic_write_json(directory / "execution/precheck/result.json", precheck_doc)
        atomic_write_json(
            directory / "execution/ready/result.json",
            {
                "status": "completed",
                "binding": binding,
                "ready": True,
                "ownership": "local_process_domain",
                "loaded_revision": binding["revision"],
                "owner_pid": 4242,
                "loaded_root": str(source),
            },
        )
        atomic_write_json(
            directory / "execution/warmup-001/result.json",
            {"status": "completed", "binding": binding},
        )
        docs = []
        for idx in (1, 2):
            doc = {
                "status": "completed",
                "binding": binding,
                "scenarios": {
                    "a": {
                        "workload": "synthetic-a",
                        "requests": 2,
                        "successes": 2,
                        "latency": a_val,
                        "units": {"a": "ms"},
                    },
                    "b": {
                        "workload": "synthetic-b",
                        "requests": 2,
                        "successes": 2,
                        "latency": b_val,
                        "units": {"b": "ms"},
                    },
                },
            }
            atomic_write_json(directory / f"execution/measure-{idx:03d}/result.json", doc)
            docs.append(doc)
        role = pending["role"]
        measured = evaluator.aggregate_service_measurements(settings, docs, role)
        gate = evaluator.service_trial_gate(
            plan, pending, measured, final_baseline=final_baseline
        )
        decision = evaluator.service_measurement_decision(
            role,
            pending.get("reference_kind"),
            gate,
            settings["quality"],
            require_quality=False,
        )
        score = None
        if decision.assessment is None:
            quality_doc = {
                "status": "completed",
                "binding": binding,
                "dataset": "synthetic",
                "scorer": "exact-v1",
                "unit": "points",
                "samples": 2,
                "quality": quality_val,
            }
            atomic_write_json(directory / "execution/quality/result.json", quality_doc)
            score = evaluator.service_quality_score(settings, quality_doc)
            reference = pending.get("initial") or pending.get("parent")
            quality_ok = evaluator.service_quality_passed(
                settings,
                score,
                reference["quality_score"] if reference else score,
            )
            decision = evaluator.service_quality_decision(role, gate, quality_ok)
        if mode == "interrupted_after_checkpoint":
            interrupted_record = {
                "schema_version": 1,
                "attempt_id": pending["attempt_id"],
                "binding": binding,
                "status": "running",
                "steps": [
                    {"id": "precheck", "status": "completed", "result": precheck_doc},
                    {"id": "service", "status": "completed", "returncode": 0},
                    {"id": "measure-001", "status": "completed"},
                    {"id": "measure-002", "status": "completed"},
                ],
                "assessment": None,
                "cleanup_verified": True,
                "checkpoint": {
                    "assessment": decision.assessment,
                    "binding": binding,
                    "measurements": measured,
                    "quality_score": score,
                },
            }
            atomic_write_json(directory / "execution/execution.json", interrupted_record)
            raise KeyboardInterrupt
        record = {
            "schema_version": 1,
            "attempt_id": pending["attempt_id"],
            "binding": binding,
            "status": "completed",
            "steps": [
                {"id": "precheck", "status": "completed", "result": precheck_doc},
                {"id": "service", "status": "completed", "returncode": 0},
                {"id": "measure-001", "status": "completed"},
                {"id": "measure-002", "status": "completed"},
            ],
            "assessment": decision.assessment,
            "cleanup_verified": True,
            "external_cleanup_verified": True,
            "measurements": measured,
            "quality_score": score,
            "profile": None,
            "elapsed_seconds": 0.02,
        }
        if behavior.get("search_only"):
            record["qualification"] = "search_only"
            record["assessment"]["eligible"] = False
        atomic_write_json(directory / "execution/execution.json", record)
        return record

    monkeypatch.setattr(executor, "execute_service_attempt", fake_execute_service_attempt)

    def start(**overrides):
        python_exe = overrides.get("python", manager.StartProjectSession.python)
        prefix = shlex.split(overrides.get("evaluation_prefix", ""))
        review = _service_review_path(
            root,
            config["conditions"],
            service_revision(repo, ["engine.py"]),
            config,
            protocol,
            python=python_exe,
            evaluation_prefix=prefix,
        )
        request = manager.StartProjectSession(
            session=root,
            repo=repo,
            include=["engine.py"],
            protocol=protocol,
            instructions=instructions,
            evaluation_mode="service_reuse",
            evaluation_config=config_path,
            condition=overrides.pop("condition", "synthetic-service"),
            target_review=review,
            rounds=10,
            max_minutes=10,
            evaluation_timeout_seconds=25,
            final_reserve_seconds=30,
            **overrides,
        )
        return manager.run_session(
            request,
            ranking_policy_for=managed_ranking_policy,
            assess_packaged=None,
        )

    def run(request_cls, **options):
        return manager.run_session(
            request_cls(session=root, **options),
            ranking_policy_for=managed_ranking_policy,
            assess_packaged=None,
        )

    def diagnose(label: str = "Service bottleneck"):
        return run(manager.DiagnoseSession, bottleneck=label, evidence=evidence_file)

    def submit(
        *,
        syntax_ok: bool = True,
        behavior: dict | None = None,
        retry_of: str | None = None,
        **changes,
    ):
        if retry_of is None or not syntax_ok or changes:
            _git_commit(repo, syntax_ok=syntax_ok, **changes)
        if behavior is not None:
            behaviors.append(behavior)
        options: dict = {"candidate": repo, "hypothesis": "Committed candidate"}
        if retry_of is not None:
            options["retry_of"] = retry_of
            options["repair_reason"] = "Repaired transient failure"
        return run(manager.EvaluateSessionRound, **options)

    def refresh(reason: str = "Refresh reference anchor"):
        return run(
            manager.RefreshSessionReferences,
            drift=True,
            reason=reason,
        )

    return SimpleNamespace(
        root=root,
        repo=repo,
        behaviors=behaviors,
        start=start,
        run=run,
        diagnose=diagnose,
        submit=submit,
        refresh=refresh,
    )


def test_retrieval_guidance_module_has_no_schema_version_branching():
    source = Path(_retrieval_guidance.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert "schema_version" not in source
    names = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name)
    }
    assert "schema_version" not in names
    assert DEFAULT_STALL_THRESHOLD == 3
    for invalid in (0, -1, True, False, 3.0):
        with pytest.raises(ValueError, match="positive integer"):
            build_retrieval_guidance([], stall_threshold=invalid)


def test_one_round_with_three_unpromoted_attempts_counts_at_most_once():
    same_round_attempts = [
        SettledRound(
            round_number=1,
            diagnosis_id="diagnosis-001",
            reference_epoch=1,
            comparable=False,
        ),
        SettledRound(
            round_number=1,
            diagnosis_id="diagnosis-001",
            reference_epoch=1,
            comparable=False,
        ),
        SettledRound(
            round_number=1,
            diagnosis_id="diagnosis-001",
            reference_epoch=1,
            comparable=True,
            promoted=False,
        ),
    ]
    assert (
        count_stalled_rounds(
            same_round_attempts,
            active_diagnosis_id="diagnosis-001",
            reference_epoch=1,
            diagnosis_required=True,
        )
        == 1
    )
    assert (
        build_retrieval_guidance(
            same_round_attempts,
            active_diagnosis_id="diagnosis-001",
            reference_epoch=1,
            diagnosis_required=True,
        )
        is None
    )

    three_rounds = [
        SettledRound(
            round_number=index,
            diagnosis_id="diagnosis-001",
            reference_epoch=1,
            comparable=True,
            promoted=False,
        )
        for index in (1, 2, 3)
    ]
    guidance = build_retrieval_guidance(
        three_rounds,
        active_diagnosis_id="diagnosis-001",
        reference_epoch=1,
        diagnosis_required=True,
        has_external_knowledge=False,
    )
    assert guidance == {
        "stalled_rounds_on_diagnosis": 3,
        "stall_threshold": 3,
        "stagnation_detected": True,
        "current_diagnosis_id": "diagnosis-001",
        "suggested_actions": [
            "revisit_diagnosis_or_escalate_abstraction",
            "search_negative_cases_for_revisit_conditions",
            "consider_fresh_subsession_for_debiased_exploration",
        ],
        "recommended_find_args": ["--kinds", "case", "--no-external"],
    }
    service_io.no_fingerprints(guidance)

    with_external = build_retrieval_guidance(
        three_rounds,
        active_diagnosis_id="diagnosis-001",
        reference_epoch=1,
        diagnosis_required=True,
        has_external_knowledge=True,
    )
    assert with_external is not None
    assert with_external["suggested_actions"] == [
        "revisit_diagnosis_or_escalate_abstraction",
        "search_negative_cases_for_revisit_conditions",
        "consult_frozen_external_channel",
        "consider_fresh_subsession_for_debiased_exploration",
    ]
    service_io.no_fingerprints(with_external)


def test_exclusions_add_zero_and_resets_clear_stagnation():
    rounds = [
        SettledRound(1, "diagnosis-001", 1, comparable=True, promoted=False),
        SettledRound(2, "diagnosis-001", 1, comparable=True, promoted=False),
        SettledRound(3, "diagnosis-001", 1, comparable=False, promoted=False),
        SettledRound(4, "diagnosis-001", 1, comparable=True, promoted=False, search_only=True),
    ]
    assert (
        count_stalled_rounds(
            rounds,
            active_diagnosis_id="diagnosis-001",
            reference_epoch=1,
            diagnosis_required=True,
        )
        == 2
    )
    assert (
        build_retrieval_guidance(
            rounds,
            active_diagnosis_id="diagnosis-001",
            reference_epoch=1,
            diagnosis_required=True,
        )
        is None
    )

    rounds.append(SettledRound(5, "diagnosis-001", 1, comparable=True, promoted=False))
    triggered = build_retrieval_guidance(
        rounds,
        active_diagnosis_id="diagnosis-001",
        reference_epoch=1,
        diagnosis_required=True,
    )
    assert triggered is not None
    assert triggered["stalled_rounds_on_diagnosis"] == 3

    promoted_reset = [
        *rounds,
        SettledRound(6, "diagnosis-001", 1, comparable=True, promoted=True),
        SettledRound(7, "diagnosis-001", 1, comparable=True, promoted=False),
    ]
    assert (
        count_stalled_rounds(
            promoted_reset,
            active_diagnosis_id="diagnosis-001",
            reference_epoch=1,
            diagnosis_required=True,
        )
        == 1
    )
    assert (
        build_retrieval_guidance(
            promoted_reset,
            active_diagnosis_id="diagnosis-001",
            reference_epoch=1,
            diagnosis_required=True,
        )
        is None
    )
    assert (
        build_retrieval_guidance(
            rounds,
            active_diagnosis_id="diagnosis-002",
            reference_epoch=1,
            diagnosis_required=True,
        )
        is None
    )
    assert (
        build_retrieval_guidance(
            rounds,
            active_diagnosis_id="diagnosis-001",
            reference_epoch=2,
            diagnosis_required=True,
        )
        is None
    )

    cross_diagnosis_same_round = [
        SettledRound(1, "diagnosis-001", 1, comparable=True, promoted=False),
        SettledRound(1, "diagnosis-002", 1, comparable=False, promoted=False),
    ]
    assert (
        count_stalled_rounds(
            cross_diagnosis_same_round,
            active_diagnosis_id="diagnosis-002",
            reference_epoch=1,
            diagnosis_required=True,
        )
        == 0
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"knowledge_allowed": False},
        {"state": "completed"},
        {"state": "needs_baseline"},
        {"state": "blocked"},
        {"pending": {"attempt_id": "round-04"}},
        {"blocked": True},
        {"diagnosis_required": True, "active_diagnosis_id": None},
    ],
)
def test_guidance_suppressed_when_knowledge_off_or_session_not_ready(kwargs: dict):
    rounds = [
        SettledRound(index, "diagnosis-001", 0, comparable=True, promoted=False)
        for index in (1, 2, 3)
    ]
    defaults = {
        "knowledge_allowed": True,
        "state": "active",
        "pending": None,
        "blocked": False,
        "diagnosis_required": True,
        "active_diagnosis_id": "diagnosis-001",
        "reference_epoch": 0,
    }
    defaults.update(kwargs)
    assert build_retrieval_guidance(rounds, **defaults) is None


def test_ordinary_session_guidance_triggers_exclusions_resets_and_invariance(
    one_shot_harness,
    monkeypatch: pytest.MonkeyPatch,
):
    h = one_shot_harness
    h.start(
        abba=True,
        rounds=16,
        candidate_static_check=True,
        external_knowledge={"channel": "cannbot-knowledge", "backend": "ascend"},
    )
    diag_id = h.diagnose("Initial ABBA bottleneck")["diagnosis"]["id"]

    static_rejected = h.submit("syntax-fail", 10, syntax_ok=False)
    assert static_rejected["latest_observation"]["assessment"]["verdict"] == "FAIL"
    assert "check.py" in static_rejected["latest_observation"]["assessment"]["reason"]
    assert "retrieval_guidance" not in h.run(manager.SessionStatus)

    quality_failed = h.submit("quality-fail", 10, correct=False)
    assert quality_failed["latest_observation"]["assessment"]["quality_passed"] is False
    assert "retrieval_guidance" not in h.run(manager.SessionStatus)

    for idx in (1, 2):
        h.submit(f"unpromoted-{idx}", 10)
        assert "retrieval_guidance" not in h.run(manager.SessionStatus)
        assert "retrieval_guidance" not in manager.inspect_session_status(h.root)

    h.submit("unpromoted-3", 10)
    for status_view in (h.run(manager.SessionStatus), manager.inspect_session_status(h.root)):
        guidance = status_view["retrieval_guidance"]
        assert guidance["stalled_rounds_on_diagnosis"] == 3
        assert guidance["stagnation_detected"] is True
        assert guidance["current_diagnosis_id"] == diag_id
        assert "search_negative_cases_for_revisit_conditions" in guidance["suggested_actions"]
        assert guidance["recommended_find_args"] == ["--kinds", "case", "--no-external"]
        assert "consult_frozen_external_channel" in guidance["suggested_actions"]
        service_io.no_fingerprints(guidance)

    with monkeypatch.context() as read_only_ctx:
        read_only_ctx.setattr(
            "inferrsi.harness.manager._runtime.session_runtime_identity",
            lambda: {"version": "drifted"},
        )
        read_only_view = manager.inspect_session_status(h.root)
        assert read_only_view["read_only"] is True
        assert "retrieval_guidance" not in read_only_view

    promoted = h.submit("promoted", 20)
    assert promoted["latest_observation"]["assessment"]["verdict"] == "PASS"
    assert "retrieval_guidance" not in h.run(manager.SessionStatus)

    for idx in (4, 5, 6):
        h.submit(f"unpromoted-after-best-{idx}", 20)
    assert h.run(manager.SessionStatus)["retrieval_guidance"]["stalled_rounds_on_diagnosis"] == 3

    h.diagnose("Revised ABBA bottleneck")
    assert "retrieval_guidance" not in h.run(manager.SessionStatus)

    for idx in (7, 8, 9):
        h.submit(f"unpromoted-diag2-{idx}", 20)
    assert h.run(manager.SessionStatus)["retrieval_guidance"]["stalled_rounds_on_diagnosis"] == 3

    exec_failed = h.submit("exec-fail", 20, fail_exec=True)
    assert exec_failed["state"] == "blocked"
    assert "retrieval_guidance" not in exec_failed
    assert "retrieval_guidance" not in h.run(manager.SessionStatus)
    _assert_no_persisted_guidance(h.root)


def test_ordinary_session_knowledge_off_suppresses_guidance(tmp_path: Path):
    repo, protocol, root = (tmp_path / name for name in ("src-off", "proto-off", "camp-off"))
    repo.mkdir()
    protocol.mkdir()
    instructions = tmp_path / "TASK.md"
    instructions.write_text("Synthetic CPU evaluation", encoding="utf-8")
    (protocol / "evaluate.py").write_text(
        """
import json, sys
from pathlib import Path
mode, supplied_source, result = sys.argv[1:]
data = json.loads((Path(supplied_source) / 'engine.json').read_text(encoding='utf-8'))
out = {'correct': True, 'dataset': 'fixture'} if mode == 'quality' else data
Path(result).write_text(json.dumps(out), encoding='utf-8')
""",
        encoding="utf-8",
    )
    (repo / "engine.json").write_text(json.dumps({"name": "base", "metric": 10}), encoding="utf-8")
    evidence_file = tmp_path / "evidence.txt"
    evidence_file.write_text("Measured CPU operation.", encoding="utf-8")
    common = '"{python}" "{protocol}/evaluate.py"'
    request = _one_shot_start_request(
        session=root,
        repo=repo,
        include=["engine.json"],
        protocol=protocol,
        instructions=instructions,
        rounds=6,
        max_minutes=3,
        evaluation_timeout_seconds=20,
        condition="no-knowledge",
        knowledge="off",
        comparison="abba",
        measure_command=common + ' measure "{candidate}" "{result}"',
        quality_command=common + ' quality "{candidate}" "{result}"',
        metric_key="metric",
        metric_unit="items/second",
        quality_benchmark="fixture",
        quality_key="correct",
        scope="cpu",
        direction="maximize",
        min_improvement_pct=5,
        repetitions=2,
        warmups=0,
    )
    manager.run_session(request, ranking_policy_for=managed_ranking_policy, assess_packaged=None)
    manager.run_session(
        manager.DiagnoseSession(session=root, bottleneck="Hotspot", evidence=evidence_file),
        ranking_policy_for=managed_ranking_policy,
        assess_packaged=None,
    )
    for idx in range(1, 5):
        (repo / "engine.json").write_text(
            json.dumps({"name": f"cand-{idx}", "metric": 10}),
            encoding="utf-8",
        )
        manager.run_session(
            manager.EvaluateSessionRound(
                session=root,
                candidate=repo,
                hypothesis=f"cand-{idx}",
            ),
            ranking_policy_for=managed_ranking_policy,
            assess_packaged=None,
        )
    assert "retrieval_guidance" not in manager.run_session(
        manager.SessionStatus(session=root),
        ranking_policy_for=managed_ranking_policy,
        assess_packaged=None,
    )
    assert "retrieval_guidance" not in manager.inspect_session_status(root)


def test_sequential_session_per_round_semantics_and_epoch_reset(one_shot_harness):
    h = one_shot_harness
    short_check = {
        "command": ["{python}", "{protocol}/evaluate.py", "short", "{baseline}", "{result}"],
        "metric_key": "metric",
        "unit": "ms",
        "max_drift_pct": 5,
        "check_point": "before_comparison",
    }
    h.start(
        guard={"max_age_seconds": 120, "short_check": short_check},
        candidate_static_check=True,
    )
    h.run(manager.BaselineSession)
    diag_id = h.diagnose("Sequential bottleneck")["diagnosis"]["id"]

    h.guard_metric.unlink()
    first = h.submit("r1-cand", 10)
    first_id = first["latest_observation"]["attempt_id"]
    assert first["latest_observation"]["assessment"]["verdict"] == "INCONCLUSIVE"

    second = h.submit("r1-cand", 10, retry_of=first_id, repair_reason="Retry probe 1")
    second_id = second["latest_observation"]["attempt_id"]
    assert second["latest_observation"]["assessment"]["verdict"] == "INCONCLUSIVE"

    h.guard_metric.write_text('{"status":"completed","metric":10,"unit":"ms"}', encoding="utf-8")
    third = h.submit("r1-cand", 10, retry_of=second_id, repair_reason="Restored short-check probe")
    assert third["latest_observation"]["assessment"]["verdict"] == "FAIL"

    _, raw_state, _ = manager.read_session_records(h.root)
    round_one_attempts = [
        item
        for item in raw_state["attempts"]
        if item["kind"] == "round" and item["round_number"] == 1
    ]
    assert len(round_one_attempts) == 3
    assert "retrieval_guidance" not in h.run(manager.SessionStatus)

    h.submit("syntax-fail", 10, syntax_ok=False)
    h.submit("quality-fail", 10, correct=False)
    assert "retrieval_guidance" not in h.run(manager.SessionStatus)

    h.submit("r3-flat", 10)
    assert "retrieval_guidance" not in h.run(manager.SessionStatus)

    h.submit("r4-flat", 10)
    for status_view in (h.run(manager.SessionStatus), manager.inspect_session_status(h.root)):
        guidance = status_view["retrieval_guidance"]
        assert guidance["stalled_rounds_on_diagnosis"] == 3
        assert guidance["current_diagnosis_id"] == diag_id
        assert "search_negative_cases_for_revisit_conditions" in guidance["suggested_actions"]
        assert guidance["recommended_find_args"] == ["--kinds", "case", "--no-external"]
        service_io.no_fingerprints(guidance)

    refreshed = h.run(
        manager.RefreshSessionReferences,
        drift=True,
        reason="Re-anchor sequential references",
    )
    assert refreshed["reference_epoch"] == 1
    assert "retrieval_guidance" not in h.run(manager.SessionStatus)
    assert "retrieval_guidance" not in manager.inspect_session_status(h.root)
    _assert_no_persisted_guidance(h.root)


def test_service_reuse_session_per_round_semantics_exclusions_resets_and_no_fingerprints(
    service_harness,
    monkeypatch: pytest.MonkeyPatch,
):
    s = service_harness
    s.start()
    s.run(manager.BaselineSession)
    diag_id = s.diagnose("Service latency bottleneck")["diagnosis"]["id"]

    a1 = s.submit(behavior={"mode": "inconclusive"}, version="r1-cand")
    a1_id = a1["latest_observation"]["attempt_id"]
    assert a1["latest_observation"]["assessment"]["verdict"] == "INCONCLUSIVE"

    a2 = s.submit(behavior={"mode": "inconclusive"}, retry_of=a1_id)
    a2_id = a2["latest_observation"]["attempt_id"]
    assert a2["latest_observation"]["assessment"]["verdict"] == "INCONCLUSIVE"

    a3 = s.submit(
        behavior={"mode": "measured", "a": 100, "b": 100},
        retry_of=a2_id,
    )
    assert a3["latest_observation"]["assessment"]["verdict"] == "FAIL"

    persisted_state = service_io.read(s.root / "state.json")
    round_one = [item for item in persisted_state["attempts"] if item.get("round_number") == 1]
    assert len(round_one) == 3
    assert "retrieval_guidance" not in s.run(manager.SessionStatus)

    precheck_bad = s.submit(behavior={"mode": "precheck_fail"}, version="r2-precheck-fail")
    assert precheck_bad["latest_observation"]["assessment"]["reason"] == "functional_check_rejected"
    assert "retrieval_guidance" not in s.run(manager.SessionStatus)

    screen_only = s.submit(
        behavior={"mode": "measured", "a": 100, "b": 100, "search_only": True},
        version="r3-search-only",
    )
    assert screen_only["latest_observation"]["execution"]["qualification"] == "search_only"
    assert "retrieval_guidance" not in s.run(manager.SessionStatus)

    s.submit(behavior={"mode": "measured", "a": 100, "b": 100}, version="r4-flat")
    assert "retrieval_guidance" not in s.run(manager.SessionStatus)

    stalled = s.submit(behavior={"mode": "measured", "a": 100, "b": 100}, version="r5-flat")

    calls: list[bool] = []

    def forbidden_sha256(*args, **kwargs):
        calls.append(True)
        raise AssertionError("Service status must not compute SHA-256 fingerprints")

    with monkeypatch.context() as guard:
        for module in (
            artifact_primitives,
            evidence,
            knowledge_capture,
            knowledge_find,
            knowledge_operations,
        ):
            guard.setattr(module, "hashlib", SimpleNamespace(sha256=forbidden_sha256))
        status_view = s.run(manager.SessionStatus)
        inspected_view = manager.inspect_session_status(s.root)
        # Even a plan carrying external settings must not advertise a service channel.
        plan = service_io.read(s.root / "plan.json")
        plan["external_knowledge"] = {"channel": "cannbot-knowledge", "backend": "ascend"}
        external_view = _state._service_status(s.root, plan, service_io.read(s.root / "state.json"))

    assert not calls
    expected = {
        "stalled_rounds_on_diagnosis": 3,
        "stall_threshold": 3,
        "stagnation_detected": True,
        "current_diagnosis_id": diag_id,
        "suggested_actions": [
            "revisit_diagnosis_or_escalate_abstraction",
            "consider_fresh_subsession_for_debiased_exploration",
        ],
    }
    for payload in (stalled, status_view, inspected_view, external_view):
        service_io.no_fingerprints(payload)
        assert payload["retrieval_guidance"] == expected

    owner_marker = s.root / "service-search-owner.json"
    owner_marker.write_text('{"search_id": "box-001"}', encoding="utf-8")
    try:
        blocked_view = _service_search.cleanup_status(s.root, status_view)
    finally:
        owner_marker.unlink()
    assert blocked_view is not None
    assert blocked_view["state"] == "blocked"
    assert "retrieval_guidance" not in blocked_view

    promoted = s.submit(behavior={"mode": "measured", "a": 90, "b": 90}, version="r6-promoted")
    assert promoted["latest_observation"]["assessment"]["verdict"] == "PASS"
    assert "retrieval_guidance" not in s.run(manager.SessionStatus)

    for idx in (7, 8, 9):
        s.submit(
            behavior={"mode": "measured", "a": 90, "b": 90},
            version=f"r{idx}-flat-after-best",
        )
    assert s.run(manager.SessionStatus)["retrieval_guidance"] == expected

    refreshed = s.refresh("Epoch re-anchor after stall")
    assert refreshed["reference_epoch"] == 1
    assert "retrieval_guidance" not in s.run(manager.SessionStatus)
    assert "retrieval_guidance" not in manager.inspect_session_status(s.root)
    _assert_no_persisted_guidance(s.root)


def test_service_reuse_knowledge_off_and_static_check_rejection(service_harness):
    s = service_harness
    s.start(knowledge="off")
    s.run(manager.BaselineSession)
    s.diagnose("Service bottleneck without knowledge")
    for idx in (1, 2, 3, 4):
        s.submit(
            behavior={"mode": "measured", "a": 100, "b": 100},
            version=f"off-{idx}",
        )
    assert "retrieval_guidance" not in s.run(manager.SessionStatus)
    assert "retrieval_guidance" not in manager.inspect_session_status(s.root)


def test_service_reuse_interrupted_executions_add_zero_even_with_checkpoint(service_harness):
    s = service_harness
    s.start()
    s.run(manager.BaselineSession)
    diag_id = s.diagnose("Service interruption check")["diagnosis"]["id"]

    s.submit(behavior={"mode": "measured", "a": 100, "b": 100}, version="r1-completed-flat")
    s.submit(behavior={"mode": "measured", "a": 100, "b": 100}, version="r2-completed-flat")
    assert "retrieval_guidance" not in s.run(manager.SessionStatus)

    pre_interrupted = s.submit(
        behavior={"mode": "interrupted_before_checkpoint"},
        version="r3-interrupted-pre-checkpoint",
    )
    pre_obs = pre_interrupted["latest_observation"]
    assert pre_obs["assessment"]["verdict"] == "INCONCLUSIVE"
    s.run(manager.ResumeSession, reason="Investigated pre-checkpoint interruption")
    assert "retrieval_guidance" not in s.run(manager.SessionStatus)

    post_interrupted = s.submit(
        behavior={"mode": "interrupted_after_checkpoint", "a": 100, "b": 100},
        retry_of=pre_obs["attempt_id"],
    )
    post_obs = post_interrupted["latest_observation"]
    assert post_interrupted["state"] == "active"
    assert post_obs["execution"]["status"] == "interrupted"
    assert post_obs["assessment"]["status"] == "completed"
    assert post_obs["assessment"]["verdict"] == "FAIL"
    assert isinstance(post_obs["assessment"]["performance"], dict)
    assert post_obs["execution"]["measurements"]["values"] == {"a": 100, "b": 100}
    assert "retrieval_guidance" not in post_interrupted
    assert "retrieval_guidance" not in s.run(manager.SessionStatus)
    assert "retrieval_guidance" not in manager.inspect_session_status(s.root)

    s.submit(behavior={"mode": "measured", "a": 100, "b": 100}, version="r4-completed-flat")
    guidance = s.run(manager.SessionStatus)["retrieval_guidance"]
    assert guidance["stalled_rounds_on_diagnosis"] == 3
    assert guidance["current_diagnosis_id"] == diag_id
    assert "recommended_find_args" not in guidance
    assert "search_negative_cases_for_revisit_conditions" not in guidance["suggested_actions"]

    promoted_interrupted = s.submit(
        behavior={"mode": "interrupted_after_checkpoint", "a": 90, "b": 90},
        version="r5-interrupted-promoted",
    )
    assert promoted_interrupted["latest_observation"]["execution"]["status"] == "interrupted"
    assert promoted_interrupted["latest_observation"]["assessment"]["verdict"] == "PASS"
    assert "retrieval_guidance" not in s.run(manager.SessionStatus)
    _assert_no_persisted_guidance(s.root)


