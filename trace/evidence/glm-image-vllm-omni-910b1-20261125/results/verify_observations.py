"""Check the summary digests against retained InferRSI observation files."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def check(label, directory, summary):
    expected = summary["observation_sha256"]
    for path in directory.glob("attempt-*/observation.json"):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            continue
        observation = json.loads(raw)
        try:
            assessment = observation["assessment"]
            verdict = assessment["verdict"]
        except (KeyError, TypeError):
            raise ValueError(
                f"{label}: original observation is missing assessment.verdict"
            ) from None
        if verdict != summary["verdict"]:
            raise ValueError(f"{label}: verdict differs from the original assessment")
        if "speedup" in summary:
            speedup = assessment.get("speedup")
            if speedup is None:
                raise ValueError(f"{label}: original assessment is missing speedup")
            if not math.isclose(speedup, summary["speedup"], rel_tol=1e-10):
                raise ValueError(f"{label}: speedup differs from the original assessment")
        print(f"{label}: {expected} {verdict}")
        return
    raise ValueError(f"{label}: no observation matches {expected} in {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path, help="original GLM-Image campaign workspace")
    workspace = parser.parse_args().workspace
    results = Path(__file__).resolve().parent
    shared = json.loads((results / "summary.json").read_bytes())
    packed = {
        row["cohort"]: row
        for row in json.loads((results.parent / "incremental" / "summary.json").read_bytes())
    }
    check(
        "shared/initial",
        workspace / "campaign/rounds/round-01",
        shared["initial_stock_qualification"],
    )
    for label, campaign, summaries in (
        ("shared", workspace / "campaign-parity", shared),
        ("packed", workspace / "next/GLM-Image", packed),
    ):
        check(f"{label}/round", campaign / "rounds/round-01", summaries["round"])
        check(f"{label}/independent_final", campaign / "final", summaries["independent_final"])


if __name__ == "__main__":
    main()
