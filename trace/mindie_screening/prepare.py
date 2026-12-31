"""Prepare CPU-only MindIE step costs before freezing an InferRSI service campaign."""

import argparse
import json
import os
import sys
import tempfile
import time
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from statistics import median


def predict(case):
    """Bound SDK startup and the complete batch with a single wall-clock timeout."""
    deadline = time.monotonic() + case["budget_seconds"]
    from inferrsi.harness.executor.local_process import execute_command
    from inferrsi.harness.executor.serving import _mindie_sim
    from inferrsi.harness.records.service_io import read

    with tempfile.TemporaryDirectory() as work:
        job = Path(work) / "job.json"
        job.write_text(json.dumps(dict(case, deadline=deadline)), encoding="utf-8")
        command = (sys.executable, "-I", "-B", _mindie_sim.__file__, str(job), "{result}")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", ASCEND_RT_VISIBLE_DEVICES="")
        run = execute_command(command, Path(work), Path(work) / "simulation", deadline,
                              environment=env, include_cleanup=True)
        if run.get("cleanup_verified") is not True:
            raise RuntimeError("Verify SDK worker cleanup before preparing a campaign")
        if run["status"] != "completed":
            case["unavailable"] = ("preparation_timeout" if run["status"] == "timeout"
                                   else "simulation_unavailable")
            return []
        result = read(Path(run["result_path"]))
        for name in ("cpu_seconds", "unavailable", "gaps", "resolved_launch", "operator_table",
                     "verification"):
            if name in result:
                case[name] = result[name]
        return result["table"]


def hotspot(report, config, sku):
    """Match the frozen operator to one occurrence in a MindIE Profiler reconciliation."""
    payload = report["payload"]
    if (report["outcome"] != "succeeded" or report.get("is_error")
            or payload["sku_id"] != sku or payload.get("alignment_inconsistent")
            or payload.get("disjoint_from_fit_lineage") is not True
            or payload.get("driver_version") != config["driver"]
            or not payload["schema_version"].startswith("mindie-profiler.reconciliation-report/")
            or payload["capture_uri"] != config["trace"]):
        raise ValueError("Profiler report does not match the frozen capture and SKU")
    occurrence = config.get("occurrence_key")
    rows = [row for row in payload["layer1_ops"] if row["match_status"] == "matched"
            and config["operator"] in (row["family"], row["obs_kernel_name"])
            and (occurrence is None or row["occurrence_key"] == occurrence)]
    if len(rows) != 1:
        raise ValueError("Expected a single selected operator. Specify its occurrence_key.")
    row = rows[0]
    return {"operator": config["operator"], "observed_us": row["obs_duration_us"],
            "predicted_us": row["pred_duration_us"], "trace": config["trace"],
            "occurrence": row["occurrence_key"], "sku": sku,
            "driver": config["driver"], "cann": config["cann"]}


def prepare(settings, case, *, report=None, cached=None):
    """Return a small, data-only extension to the task's reviewed evaluation settings."""
    from inferrsi.harness.executor.serving import _mindie_ops, _mindie_sim
    from inferrsi.harness.executor.serving._mindie_ops import step_key
    from inferrsi.harness.records.service_io import same_json

    started = time.monotonic()
    cpu = time.process_time()
    conditions = settings["conditions"]
    config = conditions["effective_config"]
    parallel = _mindie_sim.parallelism(conditions, adapter=settings.get("box_adapter"))
    if not parallel or any(not same_json(case.get(k, v), v) for k, v in parallel.items()):
        raise ValueError("Invalid or mismatched MindIE parallel deployment")
    target = dict(model=case["model"], sku=case["sku"], **parallel)
    if report is not None and (settings["protocol_id"] != "ascend-hotspot-cold-v2"
                               or target["tp"] * target["dp"] != 1 or target["expert_parallel"]):
        raise ValueError("S3 requires the single-device Ascend hotspot protocol")
    if (not target["sku"].startswith("Ascend") or not case["steps"]
            or type(case["reuse"]) is not int or case["reuse"] < 1):
        raise ValueError("Expected an Ascend target, at least one step and positive reuse")
    identity = dict(target, schema=_mindie_sim.SCHEMA, conditions=deepcopy(conditions),
                    launch=_mindie_sim.launch_inputs(conditions, settings.get("box_adapter")),
                    protocol_id=settings["protocol_id"],
                    version=version("mindie-agent"), inferrsi_version=version("inferrsi"))
    shapes = _mindie_ops.representatives(case["steps"])
    _mindie_ops.validate_pairs(case.get("operator_pairs", []), shapes)
    rows = {}
    operators = {}
    gaps = []
    if cached and same_json({"dp": 1, "expert_parallel": False, **cached["identity"]}, identity):
        rows = {step_key(r): r for r in _mindie_ops.completed(cached) if step_key(r) in shapes}
        gaps = [gap for gap in cached.get("gaps", []) if step_key(gap) in shapes]
        operators = {step_key(s): s for s in cached.get("operator_table", [])
                     if step_key(s) in shapes and (step_key(s) in rows or s.get("logical"))}
    history = case.get("history", {})
    times = [median(values) for values in history.values() if values]
    missing = [s for key, s in shapes.items() if key not in rows
               and not operators.get(key, {}).get("logical")]
    estimate = case.get("estimate_seconds", 0)
    prepared = dict(identity=identity, reuse=case["reuse"], history=history, noise=case["noise"])
    if (rows or operators) and "resolved_launch" in cached:
        prepared["resolved_launch"] = cached["resolved_launch"]
    job = dict(identity=identity, steps=missing, operator_table=[])
    if missing and not times:
        prepared["deferred"] = dict(python=sys.executable, steps=missing,
                                    estimate_seconds=estimate)
    elif missing:
        limit = min(times) * case["reuse"] / 10 - (time.monotonic() - started)
        if estimate < limit:
            job["budget_seconds"] = limit
            if estimate:
                job["steps"] = missing[:int(limit / estimate)]
            for row in predict(job):
                rows[step_key(row)] = row
            rows.update((step_key(r), r) for r in job.get("verification", []))
            for name in ("unavailable", "gaps", "resolved_launch"):
                if name in job:
                    prepared[name] = job[name]
    prepared["table"] = [rows[k] for k in shapes if k in rows and k[0] != "verify"]
    if verified := [rows[k] for k in shapes if k in rows and k[0] == "verify"]:
        prepared["verification"] = verified
    operators.update((step_key(s), s) for s in job["operator_table"])
    prepared["operator_table"] = _mindie_ops.retain_steps(
        operators[k] for k in shapes if k in operators
    )
    if "operator_pairs" in case:
        prepared["operator_pairs"] = deepcopy(case["operator_pairs"])
    _mindie_sim.merge_step_gaps(
        prepared, gaps, rows,
        requested=missing if times and (rows or "unavailable" in prepared) else (),
    )
    if not rows and "deferred" not in prepared and "unavailable" not in prepared:
        if len(prepared.get("gaps", [])) != len(shapes):
            raise ValueError("No prepared step fits the budget. Reuse a compatible table.")
        prepared["unavailable"] = "unsupported_steps"
    if "window" in case:
        prepared["window"] = case["window"]
    if report is not None:
        prepared["hotspot"] = hotspot(report, config, target["sku"])
    _mindie_ops.validate_rows(prepared, case["steps"])
    _mindie_ops.validate(prepared)
    prepared["preparation_seconds"] = time.monotonic() - started
    prepared["cpu_seconds"] = time.process_time() - cpu + job.get("cpu_seconds", 0)
    return prepared


def main():
    from inferrsi.harness.executor.serving import _mindie_ops
    from inferrsi.harness.records import service_io
    from inferrsi.harness.records.atomic_json import atomic_write_json

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("evaluation", "case", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--reuse", type=Path, help="Previously prepared evaluation settings")
    parser.add_argument("--short-measurement", action="store_true",
                        help="Include S3 device time in the task submitted for execution approval")
    args = parser.parse_args()
    settings = json.loads(args.evaluation.read_bytes())
    plan = prepare(
        settings, json.loads(args.case.read_bytes()),
        report=json.loads(args.report.read_bytes()) if args.report else None,
        cached=json.loads(args.reuse.read_bytes())["mindie_screening"] if args.reuse else None,
    )
    if args.short_measurement and "hotspot" not in plan:
        parser.error("S3 needs a matching MindIE Profiler report")
    plan["short_measurement"] = args.short_measurement
    settings["mindie_screening"] = plan
    _mindie_ops.trim_receipt(settings, plan)
    if service_io.receipt_bytes(settings) > service_io.JSON_SIZE_LIMIT:
        parser.error("Prepared settings exceed the receipt size limit")
    atomic_write_json(args.output, settings)


if __name__ == "__main__":
    main()
