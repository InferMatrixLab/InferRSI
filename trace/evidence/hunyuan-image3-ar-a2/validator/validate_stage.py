"""Recompute the two R19 comparisons from a verified archive without extracting files."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from stage_gate import evaluate, require

BUNDLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE.parents[2]))
from tools.evidence.evidence_archives import (  # noqa: E402
    normalize_manifest,
    parse_json,
    read_json,
    verify_archive,
)

ORDER = [
    ("baseline", 1),
    ("candidate", 1),
    ("candidate", 2),
    ("baseline", 2),
    ("baseline", 3),
    ("candidate", 3),
]


def recompute(files, artifact_id):
    """Historical controller outcomes are provenance, separate from R19 recomputation."""
    pins = read_json(BUNDLE / "plan/runs.json")
    require(parse_json(files["plan/runs.json"]) == pins, "archive differs from checkout pins")
    for name in ("ar-tp4.yaml", "fixed_admission.py", "stage_fixed_admission.py"):
        require(
            files["plan/" + name] == (BUNDLE / "plan" / name).read_bytes(),
            "collector or deployment mismatch",
        )
    for name in ("stage_gate.py", "validate_stage.py"):
        require(
            files["validator/" + name] == (BUNDLE / "validator" / name).read_bytes(),
            "replay code differs from manifest version",
        )

    control = "control/attempts.jsonl"
    trials, comparisons = [], {}
    grouped = defaultdict(list)
    for n, line in enumerate(files[control].splitlines(), 1):
        item = parse_json(line)
        cfg = item["configuration"]
        run, suffix = item["id"].split("/", 1)
        require(suffix == f"{cfg['arm']}/trial-{cfg['pair']:03d}", "inconsistent trial ID")
        conclusion = "INCONCLUSIVE" if run in pins else item["controller_verdict"]
        trials.append(
            dict(
                item,
                artifact_id=artifact_id,
                conclusion=conclusion,
                source_record=f"{control}#L{n}",
            )
        )
        grouped[run].append(trials[-1])
    require(len({x["id"] for x in trials}) == len(trials), "duplicate trial ID")
    require(len(trials) == 145 and len(grouped) == 30, "incomplete controller export")
    for rows in grouped.values():
        order = [(x["configuration"]["arm"], x["configuration"]["pair"]) for x in rows]
        failed = len(rows) == 1 and rows[0]["status"] == "failed"
        require(order == (ORDER[:1] if failed else ORDER), "incomplete or reordered attempts")

    def text(path):
        return files["runs/" + path].decode("utf-8")

    for run, plan in pins.items():
        rows = grouped[run]
        require(len(rows) == 6, "missing R19 controls")
        for item in rows:
            cfg = item["configuration"]
            require(
                cfg["comparison"] == plan["comparison"] and cfg["revision"] == plan[cfg["arm"]],
                "controller revision or label mismatch",
            )
            require(
                item["source_unchanged"] is True
                and item["status"] == "completed"
                and item["returncode"] == 0
                and item["metric"] == "output_tps",
                "incomplete R19 trial",
            )
        require(
            all(a["started"] < b["started"] for a, b in zip(rows, rows[1:])),
            "out-of-order R19 timestamps",
        )
        report, observed = evaluate(run, pins, lambda p: parse_json(text(p)), text)
        expected = {f"runs/{name}/result.json" for name in observed}
        actual = {p for p in files if p.startswith(f"runs/{run}/") and p.endswith("/result.json")}
        require(actual == expected, "unindexed results")
        original = defaultdict(list)
        for item in rows:
            key = item["id"]
            require(item["value"] == observed[key]["reported_tps"], "controller rate mismatch")
            original[item["configuration"]["arm"]].append(item["value"])
            item["evidence"] = "runs/" + key + "/"
            item["logged_tokens_per_second"] = observed[key]["logged_tokens_per_second"]
        a, b = (median(original[arm]) for arm in ("baseline", "candidate"))
        report["reported"] = {"baseline_tps": a, "candidate_tps": b, "gain_pct": 100 * (b - a) / a}
        comparisons[plan["comparison"]] = report
    return trials, {"attempts": len(trials), "runs": len(grouped), "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    try:
        manifest = normalize_manifest(read_json(BUNDLE / "results/artifacts.json"))
        captured = {}
        verify_archive(args.archive, manifest, capture=captured)
        spec = manifest["archive"]
        prefix = spec["root"] + "/"
        require(all(p.startswith(prefix) for p in captured), "unexpected archive root")
        files = {p.removeprefix(prefix): data for p, data in captured.items()}
        trials, summary = recompute(files, spec["id"])
        args.output.mkdir(parents=True, exist_ok=False)
        results = args.output / "results"
        results.mkdir()
        (results / "trials.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in trials),
            encoding="utf-8",
        )
        (results / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
        )
    except (ValueError, TypeError, KeyError, OSError, OverflowError, AttributeError) as error:
        print(f"Invalid replay: {error}", file=sys.stderr)
        return 1
    print("Replayed both R19 comparisons. Campaign qualification remains INCONCLUSIVE.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
