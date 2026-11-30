"""Summarize six physical attempts without mixing request and workflow clocks."""

import json
import re
import statistics
import subprocess
import sys
from pathlib import Path


def similarity(reference, comparison):
    result = subprocess.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-threads", "2", "-i", str(reference),
        "-threads", "2", "-i", str(comparison), "-filter_complex_threads", "2",
        "-lavfi", "[0:v][1:v]ssim", "-f", "null", "-",
    ], capture_output=True, text=True, check=True)
    return float(re.search(r"\bAll:([\d.]+)", result.stderr).group(1))


def main():
    root = Path(sys.argv[1])
    names = (
        "sequential-a", "sequential-b", "sequential-c",
        "abba-a-first", "abba-b", "abba-a-last",
    )
    records = {name: json.loads((root / name / "record.json").read_text()) for name in names}
    if any(row["status"] != "completed" or not row["cleanup_verified"] for row in records.values()):
        raise ValueError("All six attempts must complete with verified cleanup")


    def metrics_by_seed(*attempts):
        rows = {sample["seed"]: sample for name in attempts for sample in records[name]["samples"]}
        if len(rows) != 3:
            raise ValueError(f"Expected three measured seeds for {attempts}")
        return rows


    series = {
        "sequential_A": ("sequential-a",),
        "sequential_B": ("sequential-b",),
        "sequential_C": ("sequential-c",),
        "abba_A": ("abba-a-first", "abba-a-last"),
        "abba_B": ("abba-b",),
    }
    latency = {name: metrics_by_seed(*attempts) for name, attempts in series.items()}
    times = {
        name: [row["client_seconds"] for _, row in sorted(rows.items())]
        for name, rows in latency.items()
    }
    reference = latency["sequential_A"]
    parity = {}
    for name, attempts in series.items():
        if name == "sequential_A":
            continue
        parity[name] = {}
        for attempt in attempts:
            for row in records[attempt]["samples"]:
                seed = row["seed"]
                parity[name][seed] = similarity(
                    root / "sequential-a" / reference[seed]["video"],
                    root / attempt / row["video"],
                )
    wall = {name: row["wall_seconds"] for name, row in records.items()}
    sequential_ab = wall["sequential-a"] + wall["sequential-b"]
    abba = sum(wall[name] for name in names[3:])
    print(json.dumps({
        "attempts": [
            {
                "attempt": name,
                "ready_s": row["ready_seconds"],
                "warmup_s": row["warmup"]["client_seconds"],
                "cleanup_s": row["cleanup_seconds"],
                "wall_s": row["wall_seconds"],
                "ready_memory_mib": [gpu["memory_mib"] for gpu in row["ready_gpus"]],
                "pre_start_celsius": [gpu["temperature_c"] for gpu in row["before"]],
                "post_stop_memory_mib": [gpu["memory_mib"] for gpu in row["after"]],
                "measured_groups": [sample["group"] for sample in row["samples"]],
            } for name, row in records.items()
        ],
        "matched_AB_wall": {"sequential_s": sequential_ab, "abba_s": abba,
                            "saved_s": abba - sequential_ab,
                            "saved_percent": 100 * (abba - sequential_ab) / abba},
        "sequential_ABC_wall_s": sum(wall[name] for name in names[:3]),
        "client_samples_s": times,
        "client_medians_s": {name: statistics.median(values) for name, values in times.items()},
        "same_seed_ssim": parity,
    }, indent=2))


if __name__ == "__main__":
    main()
