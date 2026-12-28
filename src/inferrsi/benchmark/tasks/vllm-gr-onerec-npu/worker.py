# SPDX-License-Identifier: Apache-2.0
"""One fresh process per trial. Run only trusted local model and engine code."""

import gzip
import json
import math
import os
import statistics
import sys
from pathlib import Path

from baseline import collect
from grader import atomic_write_json, protocol, read, require, sha256, source_hash


def main(plan_path, digest, slot, arm):
    require(sha256(plan_path) == digest, "Unexpected measurement plan")
    plan = read(plan_path)
    root = Path.cwd()
    source = plan["sources"][arm]
    require(
        plan["protocol"] == protocol() and source_hash(root) == source,
        "The task or checkout changed before execution",
    )
    config = json.loads(os.environ["INFERRSI_ONEREC_ASSETS"])
    config.update(warmup=plan["warmup"], repeats=plan["samples"], shapes=plan["shapes"], seed=0)
    raw = collect(config)
    for name, module in tuple(sys.modules.items()):
        if name == "vllm_gr" or name.startswith("vllm_gr."):
            path = getattr(module, "__file__", None)
            if path:
                require(
                    Path(path).resolve().is_relative_to(root / "vllm_gr"),
                    f"Unexpected import location for {name}",
                )
    require(
        "vllm_gr" in sys.modules and source_hash(root) == source,
        "Missing engine or changed checkout",
    )
    raw.update(slot=slot, source=source, plan_sha256=digest)
    path = Path(os.environ["INFERRSI_RESULT_PATH"])
    data = path.with_name("observations.json.gz")
    with gzip.open(data, "wt", compresslevel=3, encoding="utf-8") as stream:
        json.dump(raw, stream, allow_nan=False, separators=(",", ":"))
    cycle = math.fsum(
        statistics.median(x["ms"] for x in c["samples"]) for c in raw["cases"].values()
    )
    atomic_write_json(path, {"metrics": {"cycle_ms": cycle}, "sha256": sha256(data)})


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])
