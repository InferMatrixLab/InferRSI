import json
import math
from collections import Counter
from pathlib import Path

ABS_TOL = 1e-12
SEEDS = (2101, 2102, 2103)


def close(actual, expected):
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=ABS_TOL):
        raise AssertionError(f"{actual!r} != {expected!r}")


def load_rows(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(rows) != 448:
        raise AssertionError(f"expected 448 rows, got {len(rows)}")
    ids = [row["trial_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise AssertionError("duplicate trial_id")
    return rows


def verify(root):
    results = root / "results"
    rows = load_rows(results / "trials.jsonl")
    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    record = json.loads((results / "external_optimization_record.json").read_text(encoding="utf-8"))

    timings = [row for row in rows if row["name"] == "timings"]
    if len(timings) != 1:
        raise AssertionError(f"expected one timings row, got {len(timings)}")
    metrics = timings[0]["metrics"]
    seed_speedups = [
        metrics[f"{seed}.b0.diffuse"] / metrics[f"{seed}.cache.diffuse"] for seed in SEEDS
    ]
    performance = summary["performance"]
    for actual, expected in zip(performance["deepseek_seed_group_speedups"], seed_speedups):
        close(actual, expected)
    if len(performance["deepseek_seed_group_speedups"]) != len(SEEDS):
        raise AssertionError("expected three retained seed speedups")
    close(performance["deepseek_10step_cachedit_recorded_speedup"], sum(seed_speedups) / 3)
    expected_range = (min(seed_speedups), max(seed_speedups))
    for actual, expected in zip(performance["deepseek_range"], expected_range):
        close(actual, expected)
    if len(performance["deepseek_range"]) != 2:
        raise AssertionError("expected a two-value retained speedup range")
    if performance["deepseek_metric_scope"] != "diffusion_stage_speedup":
        raise AssertionError("Cache-DiT metric scope must be diffusion_stage_speedup")

    metrics_by_name = {metric["name"]: metric for metric in record["metrics"]}
    opus = metrics_by_name["50-step-engine-stack-recorded-speedup"]
    close(opus["aggregate"], opus["baseline"] / opus["samples"][0])
    close(performance["opus_50_step_recorded_speedup"], opus["aggregate"])
    cache = metrics_by_name["10-step-cachedit-three-seed-diffusion-stage-recorded-speedup"]
    if cache["scope"] != "diffusion_stage":
        raise AssertionError("external record must label the Cache-DiT metric as diffusion-stage")
    for actual, expected in zip(cache["samples"], seed_speedups):
        close(actual, expected)
    if len(cache["samples"]) != len(SEEDS):
        raise AssertionError("external record must retain all three seed speedups")
    close(cache["aggregate"], sum(seed_speedups) / 3)

    digests = Counter(row["source"]["sha256"] for row in rows)
    repeated = [count for count in digests.values() if count > 1]
    accounting = summary["source_digest_accounting"]
    if accounting["unique_digests"] != len(digests):
        raise AssertionError("unique source digest count mismatch")
    if accounting["repeated_digest_groups"] != len(repeated):
        raise AssertionError("repeated source digest group count mismatch")
    if accounting["rows_in_repeated_digest_groups"] != sum(repeated):
        raise AssertionError("repeated source digest row count mismatch")
    nonzero_rc = sum(row.get("metrics", {}).get("rc", 0) != 0 for row in rows)
    if summary["execution_accounting"]["nonzero_return_code_rows"] != nonzero_rc:
        raise AssertionError("nonzero return-code row count mismatch")

    return {
        "trial_rows": len(rows),
        "unique_source_digests": len(digests),
        "repeated_digest_groups": len(repeated),
        "rows_in_repeated_digest_groups": sum(repeated),
        "nonzero_return_code_rows": nonzero_rc,
        "opus_speedup": performance["opus_50_step_recorded_speedup"],
        "cachedit_diffusion_speedup": performance["deepseek_10step_cachedit_recorded_speedup"],
    }


if __name__ == "__main__":
    print(json.dumps(verify(Path(__file__).resolve().parents[1]), sort_keys=True))
