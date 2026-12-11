"""Toy Continuous Lane smoke: proves no barrier + batch stack-once measure.

Seed tree has per-lane cost files. Each lane can lower its own cost file.
Measure = sum of all cost_*.txt integers (lower is better).

Timing hooks sleep so lane-B can finish while lane-A is still measuring,
demonstrating tickets are not barrier-synced.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .runtime import CampaignConfig, ContinuousLaneCampaign, LaneSpec
from .trees import tree_digest


def write_seed(seed: Path) -> None:
    seed.mkdir(parents=True, exist_ok=True)
    (seed / "cost_a.txt").write_text("100\n")
    (seed / "cost_b.txt").write_text("100\n")
    (seed / "cost_c.txt").write_text("100\n")
    (seed / "README").write_text("continuous-lane smoke seed\n")


def measure(tree: Path) -> float:
    total = 0.0
    for name in ("cost_a.txt", "cost_b.txt", "cost_c.txt"):
        path = tree / name
        if path.exists():
            total += float(path.read_text().strip())
    # tiny sleep so overlapping tickets are observable in events.jsonl
    time.sleep(0.02)
    return total


def _edit_lower(work: Path, lane_id: str, globs: list[str], kwargs: dict) -> None:
    target = kwargs["target"]
    drop = int(kwargs.get("drop", 10))
    delay = float(kwargs.get("edit_delay", 0.0))
    measure_delay = float(kwargs.get("measure_hold", 0.0))
    path = work / target
    value = int(path.read_text().strip())
    path.write_text(f"{max(0, value - drop)}\n")
    if delay:
        time.sleep(delay)
    # hold after edit so sibling lanes can complete while this ticket "measures"
    if measure_delay:
        time.sleep(measure_delay)


def run_smoke(campaign_dir: Path, budget: int = 6) -> dict:
    campaign_dir = Path(campaign_dir)
    seed = campaign_dir / "seed"
    write_seed(seed)

    # Lane A is slow after edit → still measuring while B/C finish (no barrier).
    lanes = [
        LaneSpec(
            lane_id="L_a",
            globs=["cost_a.txt"],
            edit=_edit_lower,
            edit_kwargs={
                "target": "cost_a.txt",
                "drop": 15,
                "edit_delay": 0.01,
                "measure_hold": 0.25,
            },
        ),
        LaneSpec(
            lane_id="L_b",
            globs=["cost_b.txt"],
            edit=_edit_lower,
            edit_kwargs={"target": "cost_b.txt", "drop": 12, "edit_delay": 0.01},
        ),
        LaneSpec(
            lane_id="L_c",
            globs=["cost_c.txt"],
            edit=_edit_lower,
            edit_kwargs={"target": "cost_c.txt", "drop": 8, "edit_delay": 0.01},
        ),
    ]
    cfg = CampaignConfig(
        campaign_dir=campaign_dir,
        seed_tree=seed,
        lanes=lanes,
        measure=measure,
        budget_total=budget,
        improvement_threshold_pct=1.0,
        seed_metric=300.0,
    )
    camp = ContinuousLaneCampaign(cfg)
    summary = camp.run()

    events = []
    events_path = campaign_dir / "events.jsonl"
    if events_path.exists():
        for line in events_path.read_text().splitlines():
            if line.strip():
                events.append(json.loads(line))

    # Prove continuous: a lane_result for B or C before A's first lane_result
    first_a = next(
        (e for e in events if e.get("kind") == "lane_result" and "L_a" in e.get("ticket_id", "")),
        None,
    )
    early_bc = [
        e
        for e in events
        if e.get("kind") == "lane_result"
        and ("L_b" in e.get("ticket_id", "") or "L_c" in e.get("ticket_id", ""))
    ]
    no_barrier = False
    if first_a and early_bc:
        no_barrier = any(e["ts"] < first_a["ts"] for e in early_bc)

    batches = [e for e in events if e.get("kind") == "batch_drain"]
    proof = {
        "flowchart": "campaign-continuous-lane-flow.html steps 01-12",
        "no_barrier_observed": no_barrier,
        "n_batch_drains": len(batches),
        "seed_digest": tree_digest(seed),
        "final_metric": summary.get("head_metric"),
        "budget_spent": summary.get("budget_spent"),
    }
    (campaign_dir / "smoke_proof.json").write_text(
        json.dumps(proof, indent=2, sort_keys=True) + "\n"
    )
    summary["smoke_proof"] = proof
    return summary


if __name__ == "__main__":
    import sys

    out = run_smoke(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/cl-smoke"))
    print(json.dumps(out, indent=2, sort_keys=True))
