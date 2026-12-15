"""Run configured Omni Bench trials against a Harness source snapshot."""

import argparse
import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path
from statistics import median

from upstream_omni import run_upstream


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def compare_metrics(current, baseline, directions):
    comparison = {}
    for key, direction in directions.items():
        before, after = baseline[key], current[key]
        if any(not finite_number(value) or value < 0 for value in (before, after)):
            raise ValueError(f"Missing or invalid comparison value for {key}")
        comparison[key] = {
            "baseline": before, "candidate": after,
            "change_pct": float((Decimal(str(after)) / Decimal(str(before)) - 1) * 100)
            if before else None,
            "direction": direction,
        }
    return comparison


def performance_gate(comparisons, max_regression_pct):
    gains = []
    regressions = []
    for load, metrics in comparisons.items():
        for metric, row in metrics.items():
            direction = 1 if row["direction"] == "maximize" else -1
            change = row["change_pct"]
            if change is not None:
                gain = change * direction
                gains.append(gain)
                if gain < -max_regression_pct:
                    regressions.append(f"{load}.{metric}")
            elif (row["candidate"] - row["baseline"]) * direction < 0:
                regressions.append(f"{load}.{metric}")
    best = max([0.0, *gains])
    return {
        "score": 1.0 if regressions else 1.0 + best / 100,
        "passed": not regressions and best > 0,
        "best_improvement_pct": best,
        "regressions": regressions,
        "max_regression_pct": max_regression_pct,
    }


def protocol_path(root, path):
    resolved = (root / path).resolve(strict=True)
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Omni Bench input must stay inside its declared root: {path}")
    return resolved


def measured_reference(campaign, metrics):
    state = read_json(campaign / "state.json")
    reference = state["initial_reference"]
    record = next(attempt for attempt in state["attempts"]
                  if attempt["attempt_id"] == reference["attempt_id"])
    observation = protocol_path(campaign, reference["observation"])
    raw = observation.read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["observation_sha256"]:
        raise ValueError("Local baseline observation changed")
    documents = []
    for name, digest in json.loads(raw)["assessment"]["evidence_files"].items():
        if name.startswith("execution/measurement-") and name.endswith("-baseline/result.json"):
            receipt = protocol_path(observation.parent, name).read_bytes()
            if hashlib.sha256(receipt).hexdigest() != digest:
                raise ValueError("Local baseline measurement changed")
            documents.append(json.loads(receipt)["metrics"])
    if not documents:
        raise ValueError("No committed local baseline measurements")
    return reference_medians(documents, metrics)


def reference_medians(documents, metrics):
    return {
        load: {key: median(doc[load][key] for doc in documents) for key in metrics}
        for load in documents[0]
    }


def run_trial(snapshot, result, protocol, *, score, reference, campaign):
    config = read_json(protocol / "omni-bench.json")
    reports = run_upstream(snapshot, result.parent, protocol / "upstream-omni",
                           collect_only=score)
    document = {"dataset": config["dataset_id"]}
    metrics = config["metrics"]
    if score:
        document["quality"] = {"passed": True, "basis": "upstream_pytest_collection"}
    else:
        document["metrics"] = {
            load: {key: report[key] for key in metrics} for load, report in reports.items()
        }
        document["requests"] = {
            load: {key: report[key] for key in (
                "num_prompts", "completed", "failed", "configured_warmups",
            )}
            for load, report in reports.items()
        }
        if snapshot.resolve() == reference.resolve():
            for report in reports.values():
                compare_metrics(report, report, metrics)
            document["performance_gate"] = {"score": 1.0}
        else:
            baseline = measured_reference(campaign, metrics)
            document["comparison"] = {
                load: compare_metrics(report, baseline[load], metrics)
                for load, report in reports.items()
            }
            document["performance_gate"] = performance_gate(
                document["comparison"], config["performance_gate"]["max_regression_pct"],
            )
    result.write_text(json.dumps(document), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("measure-snapshot", "validate-snapshot"))
    parser.add_argument("result", type=Path)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()
    run_trial(
        args.snapshot, args.result.resolve(), args.protocol,
        score=args.phase == "validate-snapshot", reference=args.reference, campaign=args.campaign,
    )
