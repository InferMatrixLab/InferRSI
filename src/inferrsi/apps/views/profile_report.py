"""Build small dashboard panels from verified raw evidence and optional paired repeats."""

import os

from inferrsi.harness.analyzer.attribution import bounded_json
from inferrsi.harness.analyzer.profile import replay_profile
from inferrsi.harness.evaluator.profile_diagnostics import compare_manifest
from inferrsi.harness.records import load_profile_receipt, service_io


def profile_panels(root, attempts):
    reports = {}
    mechanism, compared = None, set()
    try:
        path = service_io.safe_path(root, "profile-evidence/comparison.json")
        if path.exists():
            manifest, _ = bounded_json(path, 65536)
            comparison = compare_manifest(
                root, manifest, bindings_sha256=os.environ.get("INFERRSI_PROFILE_BINDINGS_SHA256")
            )
            mechanism = comparison["mechanism"]["status"]
            compared = {c["capture_id"] for c in manifest["candidate"]}
    except (KeyError, ValueError, OSError, TypeError):
        pass
    for attempt in attempts:
        capture = (attempt.get("profiling") or {}).get("capture_id")
        if not capture:
            continue
        try:
            summary = replay_profile(root, load_profile_receipt(root, capture))
        except (ValueError, OSError):
            continue
        panels = []
        for trace in summary.get("traces", [{"member": None, "summary": summary}]):
            item = trace["summary"]
            if "devices" not in item:
                continue
            panels.append(
                {
                    "member": trace["member"],
                    "rank": item["coverage"]["rank"],
                    "devices": [
                        {"device": d["device"], "category_shares": d["category_shares"]}
                        for d in item["devices"]
                    ],
                    "scopes": sorted(item["scopes"], key=lambda s: -s["total_us"])[:8],
                }
            )
        reports[capture] = {
            "traces": panels,
            "mechanism": mechanism if capture in compared else None,
        }
    return reports
