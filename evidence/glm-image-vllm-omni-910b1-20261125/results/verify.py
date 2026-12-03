"""Recompute the two managed comparisons and the direct stock/packed measurement."""

import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
ORDER = [
    "quality-baseline",
    "quality-candidate",
    "measurement-001-baseline",
    "measurement-001-candidate",
    "measurement-002-candidate",
    "measurement-002-baseline",
]


def load(path):
    return json.loads((ROOT / path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_receipt(row, reference):
    data = row["result"]
    raw = json.dumps(data, indent=2).encode()
    require(hashlib.sha256(raw).hexdigest() == row["result_file_sha256"], "Result hash")
    require(data["quality"] is True, "Quality check failed")
    images = [data["warmup_control"], *data["images"]]
    require([p["seed"] for p in images] == [107, 42, 771], "Image seeds")
    for image in images:
        require(image["sha256"] == reference[str(image["seed"])], "RGB hash changed")
    value = median(p["elapsed_s"] for p in data["images"])
    require(value == data["latency_s"], "Per-invocation median")
    return value


def compare(name, before, after, summary, baseline_key, candidate_key):
    reduction = 100 * (before - after) / before
    for field, value in (
        (baseline_key, before),
        (candidate_key, after),
        ("latency_reduction_pct", reduction),
        ("speedup", before / after),
    ):
        require(math.isclose(summary[field], value, rel_tol=1e-10), f"{name}: {field}")
    if "verdict" in summary:
        require(summary["verdict"] == ("PASS" if reduction >= 3 else "FAIL"), f"{name}: verdict")
    print(f"{name}: {before:.3f} -> {after:.3f} s/image ({reduction:.2f}%)")


def managed_trials(name, trials, spec, candidate_digest):
    link = load("results/managed-inputs.json")[name]
    receipt_path = f"results/input-pins-{name}.json"
    for key, path in (("trials", trials), ("receipt", receipt_path)):
        require(link[key] == path, f"{name}: {key} path")
        digest = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        require(link[f"{key}_sha256"] == digest, f"{name}: {key} hash")
    receipt = load(receipt_path)
    run = load("plan/runspec.json")
    expected = {
        "cohort": name,
        "baseline_revision": spec["baseline"],
        "candidate_revision": spec["candidate"],
        "baseline_snapshot_sha256": spec["baseline_snapshot_sha256"],
        "candidate_snapshot_sha256": candidate_digest,
        "inferrsi_revision": spec["inferrsi"],
        "protocol_sha256": spec["protocol_sha256"],
        "runtime_image_id": run["runtime_image_id"],
    }
    for field, value in expected.items():
        require(receipt[field] == value, f"{name}: {field}")
    return load(trials)


def check_cohorts(cohorts, summaries, reference, packed):
    require([c["cohort"] for c in cohorts] == ["round", "independent_final"], "Cohort names")
    for cohort in cohorts:
        phase = cohort["cohort"]
        rows = cohort["trials"]
        require([r["invocation"] for r in rows] == ORDER, "AB/BA order")
        samples = {"baseline": [], "candidate": []}
        control_hash = None
        for row in rows:
            step = row["invocation"]
            value = read_receipt(row, reference)
            if step.startswith("measurement"):
                samples[step.split("-")[-1]].append(value)
            elif packed:
                data = row["result"]
                control = data["different_seed_control"]
                require(
                    control["seed"] == 43 and control["sha256"] != reference["42"],
                    "Changing the teapot seed must change its RGB bytes",
                )
                if step == "quality-baseline":
                    control_hash = control["sha256"]
                else:
                    require(control_hash == control["sha256"], "Changed-seed parity")
                    exact = {
                        s: {"max_channel_delta": 0, "differing_pixels": 0}
                        for s in ("107", "42", "771", "43")
                    }
                    require(data["comparisons"] == exact, "Per-pixel comparisons")
        compare(
            "packed/" + phase if packed else "shared/" + phase,
            median(samples["baseline"]),
            median(samples["candidate"]),
            summaries[phase],
            "baseline_s",
            "candidate_s",
        )


if __name__ == "__main__":
    pins = load("validator/reference.json")
    require(pins == load("incremental/validator/reference.json"), "Reference changed")
    packed = load("incremental/decision.json")
    shared_rows = managed_trials(
        "shared", "results/trials.json", load("plan/runspec.json"),
        packed["baseline_snapshot_sha256"]
    )
    packed_rows = managed_trials(
        "packed", "incremental/trials.json", packed, packed["candidate_sha256"]
    )
    check_cohorts(shared_rows, load("results/summary.json"), pins, False)
    inc = load("incremental/summary.json")
    check_cohorts(packed_rows, {r["cohort"]: r for r in inc}, pins, True)
    direct = load("results/direct-stock-packed.json")
    inputs = direct["inputs"]
    require(inputs["receipt"] == "results/input-pins-direct.json", "Direct input receipt")
    receipt = load(inputs["receipt"])
    require(
        hashlib.sha256((ROOT / inputs["receipt"]).read_bytes()).hexdigest()
        == inputs["receipt_sha256"],
        "Direct input receipt hash",
    )
    for field, reference in (
        ("baseline_revision", direct["stock_revision"]),
        ("candidate_revision", direct["packed_revision"]),
        ("runtime_image_id", inputs["runtime_image_id"]),
        ("inferrsi_revision", inputs["protocol_inferrsi_revision"]),
    ):
        require(receipt[field] == reference, f"Direct input: {field}")
    rows = direct["trials"]
    require(all(row["phase"] == "measurement" for row in rows), "Direct timing phase")
    require(
        [r["arm"] for r in rows] == ["01-stock", "02-packed", "03-packed", "04-stock"],
        "Direct AB/BA order",
    )
    values = [read_receipt(row, pins) for row in rows]
    compare(
        "stock to packed",
        median([values[0], values[3]]),
        median(values[1:3]),
        direct,
        "stock_s",
        "packed_s",
    )

    for stage, field in (("autoregressive", "stage_0_gen_ms"), ("diffusion", "stage_1_gen_ms")):
        stage_seconds = [
            median(image["stage_durations"][field] for image in row["result"]["images"]) / 1000
            for row in rows
        ]
        stock_s = median([stage_seconds[0], stage_seconds[3]])
        packed_s = median(stage_seconds[1:3])
        summary = direct["stage_seconds_per_image"][stage]
        for arm, value in (("stock", stock_s), ("packed", packed_s)):
            require(math.isclose(summary[arm], value, rel_tol=1e-10), f"{stage}: {arm} timing")
        print(f"stock to packed/{stage}: {stock_s:.2f} -> {packed_s:.2f} s/image")
