"""Synthetic user approval for integration tests that exercise measured campaigns."""

import io
import json
import shlex
from contextlib import redirect_stdout
from pathlib import Path

from inferrsi.apps.cli import intake_contract as intake
from inferrsi.apps.cli import main, task_intake
from inferrsi.apps.cli.arguments import parser
from inferrsi.harness.executor import service_revision, validate_service_settings
from inferrsi.harness.executor.candidates import identity
from tests.fixtures.target_review import calibrated_start


def write_start_record(arguments, *, overrides=None):
    """Seed supplied project and acceptance inputs without approving the brief."""
    args = parser().parse_args(arguments)
    path = args.session.with_suffix(".intake.json")
    fixture = Path(__file__).parent / "intake/performance/complete.json"
    data = json.loads(fixture.read_text())
    values = {**data["fields"]["values"], **data["acceptance"]["values"]}
    cfg = (json.loads(args.evaluation_config.read_text(encoding="utf-8"))
           if args.evaluation_config is not None else None)
    guard = (cfg.get("reference_guard") if cfg is not None else
             json.loads(args.reference_guard.read_text(encoding="utf-8"))
             if args.reference_guard is not None else None)
    legacy_service = args.evaluation_mode == "service_reuse" and guard is None
    comparison = args.comparison or (
        "service_reuse" if legacy_service else
        "abba" if args.evaluation_mode == "abba" else "reference_then_candidate"
    )
    values.update(
        {
            "optimization.repository": str(args.repo.resolve()),
            "environment.rounds": args.rounds,
            "environment.max_minutes": args.max_minutes,
            intake.COMPARISON: comparison,
            "protocol.target_kind": "absolute",
        }
    )
    if comparison == "reference_then_candidate":
        values[intake.EXECUTION_PROTOCOL] = "attempt" if cfg is not None else "task_protocol"
        if guard is not None:
            values[intake.REFERENCE_GUARD] = guard
    if cfg is not None:
        validate_service_settings(cfg)
        obj = next(o for o in cfg["objectives"] if o["id"] == cfg["ranking"][0])
        q = cfg["quality"]
        cmp = "at_least" if q["direction"] == "maximize" else "at_most"
        relative = q["mode"] == "baseline_comparison"
        values.update(
            {
                "acceptance.baseline_revision": service_revision(args.repo, args.include),
                "acceptance.metric_key": obj["key"],
                "acceptance.metric_unit": obj["unit"],
                "acceptance.direction": obj["direction"],
                "acceptance.min_improvement_pct": obj["gain_threshold"],
                "protocol.target_value": obj["domain"]["max"]
                if obj["direction"] == "minimize"
                else obj["domain"]["min"],
                "protocol.quality_benchmark": q["dataset"],
                "protocol.quality_metric": q["key"],
                "protocol.quality_unit": q["unit"],
                "protocol.quality_comparator": cmp,
                "protocol.quality_limit": q["tolerance" if relative else "threshold"],
                "protocol.service_lifecycle": "fixture owned process",
                "protocol.profiling": "yes"
                if "profile" in cfg["commands"] or "profiler" in cfg else "no",
                "optimization.workload": cfg["conditions"]["workload"],
                "optimization.model": cfg["conditions"]["model"],
                "protocol.timing_boundary": cfg["conditions"]["timing_scope"],
                "environment.repetitions": cfg["sampling"]["baseline"]["repetitions"],
                "environment.baseline_command": shlex.join(cfg["commands"]["measure"]),
                "environment.candidate_command": shlex.join(cfg["commands"]["measure"]),
                "environment.quality_command": shlex.join(cfg["commands"]["quality"]),
            }
        )
    else:
        values.update(
            {
                "acceptance.baseline_revision": identity(args.repo, args.include),
                "acceptance.metric_key": args.metric_key,
                "acceptance.metric_unit": args.metric_unit,
                "acceptance.direction": args.direction,
                "acceptance.min_improvement_pct": args.min_improvement_pct,
                "protocol.target_value": 10000 if args.direction == "minimize" else 0,
                "protocol.quality_benchmark": args.quality_benchmark,
                "protocol.quality_metric": args.quality_key,
                "protocol.quality_comparator": "equal",
                "protocol.quality_limit": 1,
                "protocol.quality_unit": "boolean",
                "protocol.timing_boundary": args.scope,
                "environment.repetitions": args.repetitions,
                "environment.baseline_command": args.measure_command,
                "environment.candidate_command": args.measure_command,
                "environment.quality_command": args.quality_command,
            }
        )
    values.update(overrides or {})
    spec = task_intake.load_spec("task-performance")
    record = intake.new_record("task-performance", record_id="fixture-user")
    if legacy_service:
        # Seed the field as stored by the old intake spec, before the new choices applied.
        record["fields"][intake.COMPARISON] = {
            "value": "service_reuse", "source": "prompt", "status": "confirmed",
        }
    record = intake.set_fields(record, spec, values, source="prompt")
    accepted = {key: value for key, value in values.items() if key.startswith("acceptance.")}
    record = intake.set_fields(record, spec, accepted, source="issue")
    task_intake.write_record(path, record)
    return path


def approved_start(arguments, *, overrides=None):
    if "--target-review" not in arguments:
        arguments = calibrated_start(arguments)
    path = write_start_record(arguments, overrides=overrides)
    invocation = [*arguments, "--intake", str(path)]
    output = io.StringIO()
    with redirect_stdout(output):
        assert main([*invocation, "--prepare-intake"]) == 0, output.getvalue()
        brief = json.loads(output.getvalue())["task_brief"]
        assert (
            main(
                [
                    "task",
                    "intake",
                    "answer",
                    "--record",
                    str(path),
                    "--question",
                    brief["id"],
                    "--value",
                    "approve",
                    "--json",
                ]
            )
            == 0
        )
    return invocation


def preparation_arguments(arguments):
    """Reach Harness validation with a complete planning brief even for invalid flags."""
    args = parser().parse_args(arguments)
    path = args.session.with_suffix(".intake.json")
    fixture = Path(__file__).parent / "intake/performance/complete.json"
    data = json.loads(fixture.read_text())
    spec = task_intake.load_spec("task-performance")
    record = intake.new_record("task-performance", record_id="fixture-user")
    record = intake.set_fields(record, spec, data["fields"]["values"], source="prompt")
    record = intake.set_fields(record, spec, {**data["acceptance"]["values"],
                               intake.REFERENCE: data["fields"]["values"][intake.REFERENCE]},
                               source="issue")
    task_intake.write_record(path, record)
    return [*arguments, "--intake", str(path), "--prepare-intake"]
