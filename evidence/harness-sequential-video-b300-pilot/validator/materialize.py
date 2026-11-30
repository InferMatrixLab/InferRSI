"""Project retained video runs into public trial indexes and timing summaries."""

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

COMPARISON_REVISION = "5798ec47650442c3303f16f423d64328bcd1b08d"
MODEL_REVISION = "3e187042a324f6f5fb68fd22110a78725253de8f"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def range_of(scores):
    values = list(scores.values())
    return {"minimum": min(values), "maximum": max(values)}


def compact_trial(root, name, experiment, phase, edge, *, included=True):
    path = root / name / "record.json"
    record = read(path)
    samples = record["samples"]
    times = [sample["client_seconds"] for sample in samples]
    if included and (
        record["status"] != "completed" or not record["cleanup_verified"] or not times
    ):
        raise ValueError(f"Expected a completed trial with cleanup proof: {name}")
    metadata = [
        {key: sample[key] for key in ("seed", "bytes", "sha256", "stream")}
        for sample in [record.get("warmup"), *samples] if sample is not None
    ]
    row = {
        "experiment": experiment,
        "attempt_id": name,
        "schedule": phase,
        "edge": edge,
        "variant": record["variant"],
        "status": record["status"],
        "startup_s": record.get("ready_seconds"),
        "warmup_s": record.get("warmup", {}).get("client_seconds"),
        "cleanup_s": record["cleanup_seconds"],
        "attempt_wall_s": record["wall_seconds"],
        "measured_requests": len(times),
        "request_latency_s": {
            "minimum": min(times), "median": statistics.median(times), "maximum": max(times),
        } if times else None,
        "post_stop_gpu_memory_mib": [gpu["memory_mib"] for gpu in record["after"]],
        "cleanup_verified": record["cleanup_verified"],
        "included_in_matched_totals": included,
        "record_sha256": digest(path),
    }
    return row, {
        "record_sha256": row["record_sha256"],
        "rendered_media_count": len(metadata),
        "rendered_media_receipts_sha256": hashlib.sha256(
            json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }


def project_run(root, experiment):
    plan = read(root / "plan.json")
    plan.pop("device_ids", None)
    plan["comparison_source_revision"] = COMPARISON_REVISION
    plan["model_repository"] = "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers"
    plan["model_revision"] = MODEL_REVISION
    summary = read(root / "summary.json")
    if experiment == "pilot":
        jobs = [
            (name, "sequential" if index < 3 else "abba", None if index < 3 else "AB")
            for index, (name, _, _) in enumerate(plan["schedule"])
        ]
        summary = {
            "matched_AB_wall": summary["matched_AB_wall"],
            "client_medians_s": summary["client_medians_s"],
            "same_seed_ssim": {
                name: range_of(scores) for name, scores in summary["same_seed_ssim"].items()
            },
        }
    else:
        jobs = [(job[0], "sequential", None) for job in plan["sequential_jobs"]]
        jobs.extend(
            (job[0], "abba", edge)
            for edge, edge_jobs in plan["abba_jobs"].items() for job in edge_jobs
        )
        plan["selection"] = read(root / "selection.json")
        for result in summary["sequential_variants"].values():
            result["same_seed_ssim"] = range_of(result["same_seed_ssim"])

    rows, receipts = [], {}
    for name, phase, edge in jobs:
        row, receipt = compact_trial(root, name, experiment, phase, edge)
        rows.append(row)
        receipts[name] = receipt
    found = {directory.parent.name for directory in root.glob("*/record.json")}
    if found != set(receipts):
        raise ValueError(f"Trial index mismatch for {experiment}: {sorted(found ^ set(receipts))}")

    by_edge, seq_times = defaultdict(float), {}
    for row in rows:
        if row["schedule"] == "abba":
            by_edge[row["edge"]] += row["attempt_wall_s"]
        else:
            seq_times[row["variant"]] = row["attempt_wall_s"]
    if experiment == "pilot":
        matched = summary["matched_AB_wall"]
        checks = [
            (matched["sequential_s"], seq_times["A"] + seq_times["B"]),
            (matched["abba_s"], by_edge["AB"]),
        ]
    else:
        seq_cumulative, abba_cumulative = seq_times["A"], 0.0
        checks = []
        for row in summary["comparisons"]:
            edge = row["edge"]
            seq_cumulative += seq_times[edge[1]]
            abba_cumulative += by_edge[edge]
            checks.extend([
                (row["sequential_cumulative_wall_s"], seq_cumulative),
                (row["abba_cumulative_wall_s"], abba_cumulative),
            ])
    if any(not math.isclose(reported, measured) for reported, measured in checks):
        raise ValueError(f"Summary cannot be recomputed from the trial index for {experiment}")
    if experiment == "chain":
        seq_start = read(root / "sequential-a" / "record.json")["started_at"]
        abba_start = read(root / plan["abba_jobs"]["AB"][0][0] / "record.json")["started_at"]
        for row in summary["comparisons"]:
            edge = row["edge"]
            seq_end = read(root / f"sequential-{edge[1].lower()}" / "record.json")["ended_at"]
            abba_end = read(root / plan["abba_jobs"][edge][-1][0] / "record.json")["ended_at"]
            row["sequential_schedule_span_s"] = seq_end - seq_start
            row["abba_schedule_span_s"] = abba_end - abba_start
    if experiment == "chain":
        discarded = []
        for path in sorted((root / "discarded").glob("*/record.json")):
            name = path.parent.name
            phase = "abba" if name.startswith("abba-") else "sequential"
            edge = name.split("-")[1].upper() if phase == "abba" else None
            row, receipt = compact_trial(
                root / "discarded", name, experiment, phase, edge, included=False,
            )
            receipts[name] = {**receipt, "retained_under": "discarded"}
            discarded.append(row)
        rows.extend(discarded)
        summary["excluded_launches"] = len(discarded)
        summary["excluded_attempt_wall_s"] = sum(row["attempt_wall_s"] for row in discarded)
    source = {
        "plan_sha256": digest(root / "plan.json"),
        "summary_sha256": digest(root / "summary.json"),
        "trials": receipts,
    }
    return plan, summary, rows, source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--chain", type=Path)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    results = args.bundle / "results"
    plans = args.bundle / "plan"
    results.mkdir(parents=True, exist_ok=True)
    plans.mkdir(parents=True, exist_ok=True)
    summaries, rows, sources, paths = {}, [], {}, []
    runs = [("pilot", args.pilot)]
    if args.chain:
        runs.append(("chain", args.chain))
    for name, root in runs:
        plan, summary, trials, source = project_run(root, name)
        plan_path = plans / f"{name}.json"
        write(plan_path, plan)
        paths.append(plan_path)
        summaries[name] = summary
        rows.extend(trials)
        sources[name] = source
    write(results / "summary.json", {
        "qualification": "INCONCLUSIVE",
        "scope": "Exploratory schedule measurements for the proposed project comparison RFC.",
        "runs": summaries,
    })
    write(results / "source-receipts.json", sources)
    (results / "trials.jsonl").write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    paths.extend([
        results / "summary.json", results / "source-receipts.json", results / "trials.jsonl",
        args.bundle / "model.sha256",
    ])
    write(results / "core-integrity.json", {
        path.relative_to(args.bundle).as_posix(): digest(path) for path in paths
    })
    print(f"Wrote and reconciled {len(rows)} trial index rows")


if __name__ == "__main__":
    main()
