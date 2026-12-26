"""Synthetic CPU worker for protocol/process tests, never a VBench quality test."""

import argparse
import sys
from pathlib import Path

from inferrsi.benchmark.artifacts import sha256, write_json
from inferrsi.benchmark.validators import vbench, vbench_context


def context(plan, protocol):
    _, artifacts = vbench_context.fixed_bindings(plan, protocol)
    result = {"runtime": {"python": sys.executable, "python_sha256": sha256(sys.executable),
                          "dependency_sha256": sha256(plan["provenance"]["fixture_runtime"])},
              "artifacts": artifacts}
    if plan.get("scoring_context") is not None and result != plan["scoring_context"]:
        raise ValueError("Actual synthetic runtime/artifacts changed")
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ("protocol", "result"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    plan = vbench.read(args.protocol / "quality.json")
    actual = context(plan, args.protocol)
    if args.probe:
        write_json(args.result, actual)
        return
    meta = vbench.read(args.run / "metadata.json")
    dimensions = {}
    for name in vbench.DIMENSIONS:
        rows = [{"video_path": video, "video_results": vbench.read(video)["quality"]}
                for entry in meta if name in entry["dimension"] for video in entry["video_list"]]
        dimensions[name] = [(sum(r["video_results"] for r in rows) / len(rows)
                             if rows else None), rows]
    write_json(args.result, {"identity": vbench.read(args.run / "identity.json"),
                             "media_contract_passed": True, "dimensions": dimensions,
                             "scoring_context": context(plan, args.protocol)})


if __name__ == "__main__":
    main()
