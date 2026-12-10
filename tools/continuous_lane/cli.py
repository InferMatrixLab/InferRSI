"""CLI entry for Continuous Lane campaigns."""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from .runtime import CampaignConfig, ContinuousLaneCampaign, LaneSpec


def _load_callable(spec: str):
    """Load 'package.module:attr' callable."""
    mod_name, _, attr = spec.partition(":")
    if not mod_name or not attr:
        raise ValueError(f"expected module:attr, got {spec!r}")
    module = importlib.import_module(mod_name)
    return getattr(module, attr)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="continuous-lane",
        description="Offline Continuous Lane (campaign-continuous-lane-flow.html steps 01–12)",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="Run a campaign from a JSON config")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--campaign-dir", type=Path, required=True)

    smoke = sub.add_parser("smoke", help="Built-in toy campaign proving no-barrier + batch")
    smoke.add_argument("--campaign-dir", type=Path, required=True)
    smoke.add_argument("--budget", type=int, default=6)

    status = sub.add_parser("status", help="Print summary.json / head")
    status.add_argument("--campaign-dir", type=Path, required=True)

    return p


def _run_from_config(config_path: Path, campaign_dir: Path) -> dict:
    raw = json.loads(config_path.read_text())
    measure = _load_callable(raw["measure"])
    lanes = []
    for item in raw["lanes"]:
        edit = _load_callable(item["edit"])
        lanes.append(
            LaneSpec(
                lane_id=item["lane_id"],
                globs=list(item["globs"]),
                edit=edit,
                edit_kwargs=dict(item.get("edit_kwargs") or {}),
            )
        )
    cfg = CampaignConfig(
        campaign_dir=campaign_dir,
        seed_tree=Path(raw["seed_tree"]),
        lanes=lanes,
        measure=measure,
        budget_total=int(raw.get("budget_total", 12)),
        improvement_threshold_pct=float(raw.get("improvement_threshold_pct", 1.0)),
        max_inflight=raw.get("max_inflight"),
        seed_metric=raw.get("seed_metric"),
    )
    return ContinuousLaneCampaign(cfg).run()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "smoke":
        from . import smoke_demo

        summary = smoke_demo.run_smoke(args.campaign_dir, budget=args.budget)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.cmd == "run":
        summary = _run_from_config(args.config, args.campaign_dir)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.cmd == "status":
        summary_path = args.campaign_dir / "summary.json"
        head_path = args.campaign_dir / "head.json"
        out = {}
        if head_path.exists():
            out["head"] = json.loads(head_path.read_text())
        if summary_path.exists():
            out["summary"] = json.loads(summary_path.read_text())
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
