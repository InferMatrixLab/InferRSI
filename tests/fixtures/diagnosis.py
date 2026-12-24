"""Synthetic bottleneck evidence for optimization workflow tests."""


def diagnosis_steps():
    return [
        {"step": "objective", "status": "recorded", "result": "Decode TPOT, ms/token."},
        {"step": "hotspot", "status": "recorded", "result": "Worker step 42."},
        {"step": "scope", "status": "recorded", "result": "Request 17 in step 42."},
        {"step": "metrics", "status": "recorded", "result": "3 ms gap in worker.json."},
        {"step": "attribution", "status": "recorded", "result": "等待主机提交"},
        {"step": "kernel", "status": "skipped", "result": "Device idle in this gap."},
        {"step": "confirmation", "status": "pending", "result": "Awaiting controlled replay."},
    ]


def diagnosis_evidence(root):
    summary = root.with_name(root.name + "-measurement.txt")
    summary.write_text("Synthetic workload: reference operation took 4 ms.", encoding="utf-8")
    return summary


def diagnosis_args(root, *command):
    return [*command, "diagnose", "--session", str(root),
            "--bottleneck", "Reference operation", "--evidence", str(diagnosis_evidence(root))]
