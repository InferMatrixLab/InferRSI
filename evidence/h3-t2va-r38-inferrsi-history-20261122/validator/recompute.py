import json
import math
from collections import Counter
from pathlib import Path

ABS_TOL = 1e-12


def close(actual, expected):
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=ABS_TOL):
        raise AssertionError(f"{actual!r} != {expected!r}")


def verify(root):
    results = root / "results"
    rows = [
        json.loads(line)
        for line in (results / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if len(rows) != 38:
        raise AssertionError(f"expected 38 rows, got {len(rows)}")
    expected_ids = [f"r{number}" for number in range(1, 39)]
    if [row["observation_id"] for row in rows] != expected_ids:
        raise AssertionError("round observation IDs are incomplete or out of order")
    if [row["round"] for row in rows] != list(range(1, 39)):
        raise AssertionError("round numbers are incomplete or out of order")

    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    record = json.loads((results / "external_optimization_record.json").read_text(encoding="utf-8"))
    if summary["verdict"] != "INCONCLUSIVE":
        raise AssertionError("historical bundle must remain INCONCLUSIVE")
    if summary["observation_rows"] != len(rows):
        raise AssertionError("observation row count mismatch")

    for field, key in (
        ("decision", "decision_counts"),
        ("historical_performance_label", "historical_performance_label_counts"),
        ("historical_quality_label", "historical_quality_label_counts"),
    ):
        actual = dict(sorted(Counter(row[field] for row in rows).items()))
        if summary[key] != actual:
            raise AssertionError(f"{key} mismatch")
    metric_rows = sum(bool(row["metrics"]) for row in rows)
    if summary["rows_with_recorded_metrics"] != metric_rows:
        raise AssertionError("rows_with_recorded_metrics mismatch")

    r36 = rows[35]
    r38 = rows[37]
    r36_metrics = {metric["name"]: metric for metric in r36["metrics"]}
    r38_metrics = {metric["name"]: metric for metric in r38["metrics"]}
    performance = summary["r38_recorded_performance"]
    five_name = "5s HTTP E2E median"
    fifteen_name = "15s HTTP E2E median"
    close(performance["five_second_e2e_median_s"], r38_metrics[five_name]["recorded_aggregate"])
    close(
        performance["fifteen_second_e2e_median_s"], r38_metrics[fifteen_name]["recorded_aggregate"]
    )
    close(performance["five_second_rtf"], performance["five_second_e2e_median_s"] / 5.0)
    close(performance["fifteen_second_rtf"], performance["fifteen_second_e2e_median_s"] / 15.0)
    close(
        performance["r36_to_r38_five_second_improvement_pct"],
        (
            r36_metrics[five_name]["recorded_aggregate"]
            - r38_metrics[five_name]["recorded_aggregate"]
        )
        / r36_metrics[five_name]["recorded_aggregate"]
        * 100.0,
    )
    close(
        performance["r36_to_r38_fifteen_second_improvement_pct"],
        (
            r36_metrics[fifteen_name]["recorded_aggregate"]
            - r38_metrics[fifteen_name]["recorded_aggregate"]
        )
        / r36_metrics[fifteen_name]["recorded_aggregate"]
        * 100.0,
    )

    record_metrics = {metric["name"]: metric for metric in record["metrics"]}
    close(
        record_metrics["5-second-http-e2e-historical-median"]["aggregate"],
        performance["five_second_e2e_median_s"],
    )
    close(
        record_metrics["15-second-http-e2e-historical-median"]["aggregate"],
        performance["fifteen_second_e2e_median_s"],
    )
    if record["performance_verdict"] != "INCONCLUSIVE":
        raise AssertionError("public record must not promote historical PASS")

    return {
        "observation_rows": len(rows),
        "rows_with_recorded_metrics": metric_rows,
        "five_second_rtf": performance["five_second_rtf"],
        "fifteen_second_rtf": performance["fifteen_second_rtf"],
        "verdict": summary["verdict"],
    }


if __name__ == "__main__":
    print(json.dumps(verify(Path(__file__).resolve().parents[1]), sort_keys=True))
