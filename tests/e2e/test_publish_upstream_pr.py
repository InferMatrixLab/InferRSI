import json
import runpy
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[2]
PUBLISHER = REPOSITORY / ".buildkite" / "publish_upstream_pr.py"
TASK = Path(__file__).parent / "task" / "qwen-image-21-turbo-agent.json"


def test_publish_describes_verified_final_performance():
    validation = runpy.run_path(str(PUBLISHER))["_validation_section"]
    benchmark = json.loads(TASK.read_text(encoding="utf-8"))["omni_bench"]
    comparisons = {
        f"{case}.c{benchmark['concurrency']}": {
            "mean_e2el_ms": {"baseline": 1000, "candidate": 980, "direction": "minimize"},
            "request_throughput": {"baseline": 1.0, "candidate": 0.99, "direction": "maximize"},
        }
        for case in benchmark["upstream_cases"]
    }
    manifest = {
        "final_attempt_id": "a" * 32,
        "final_retest_initiator": "pytest_fallback",
        "final_measurements": [{"receipt_sha256": "b" * 64, "comparison": comparisons}],
    }
    url = "https://buildkite.com/infermatrixlab/inferrsi/builds/28"
    body = validation(manifest, benchmark, url)

    assert "## Validation" in body
    assert "(Pytest fallback)" in body
    assert "Mean E2E latency (ms) | 1000.000 | 980.000 | -2.00%" in body
    assert "Request throughput (req/s) | 1.000 | 0.990 | -1.00%" in body
    assert f"[Buildkite evidence]({url})" in body
    assert all(f"`{case}`" in body for case in comparisons)

    next(iter(comparisons.values()))["request_throughput"]["candidate"] = 0.90
    with pytest.raises(ValueError, match="performance gate"):
        validation(manifest, benchmark, url)
