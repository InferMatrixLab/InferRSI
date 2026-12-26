"""Check a historical index and reproduce its summary, offline, without model data."""

import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POOLS = {"F099.5": ("F099.1", "F099.4"), "F099.6": ("F099.2", "F099.3")}


def require(ok, context):
    if not ok:
        raise ValueError(context)


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def evaluation_stats(rows, config):
    """Keep source credits, including invalid ones, separate from terminal outcomes."""
    totals = Counter()
    candidates = {}
    for row in rows:
        label = row["id"]
        counts = row["outcomes"]
        n = row["count"]
        failed = sum(row["explicit_errors"].values())
        require(set(counts) <= {"credited", "not_credited", "failed", "unscored"}, label)
        require(all(type(v) is int and v >= 0 for v in counts.values()), label)
        require(sum(counts.values()) == sum(row["stops"].values()) == n, label)
        require(counts.get("failed", 0) == failed, label)
        errors = row["failure_text_credited"]
        require(0 <= errors <= row["explicit_errors"].get("explicit_failure_text", 0), label)
        raw = row["reported_correct"]
        if raw is None:
            require(row["recorded_metric"] is None and not errors, label)
            require(n == failed + counts.get("unscored", 0), label)
        else:
            require(n > 0 and raw == counts.get("credited", 0) + errors, label)
            require(
                not counts.get("unscored") and abs(raw / n - row["recorded_metric"]) < 0.000051,
                label,
            )
            totals["scored"] += n
        totals.update(
            predictions=n,
            failed=failed,
            invalid_credits=errors,
            runs_with_invalid_credits=int(errors > 0),
        )
        version = row["configuration"].get("candidate")
        if version:
            require(version not in candidates, label)
            candidates[version] = row

    require(set(candidates) == {"v15", "v16", "v17", "v21"}, "candidate coverage")
    for version in ("v15", "v16", "v17"):
        row = candidates[version]
        require(row["status"] == "failed" and row["outcomes"] == {"failed": 198}, version)

    final = candidates["v21"]
    require(final["stops"] == {"stop": 198} and final["status"] == "completed", "v21 stop")
    require(
        not final["explicit_errors"] and final["configuration"]["dataset"] == "gpqa_diamond",
        "v21 scope",
    )
    for key in ("max_tokens", "temperature", "top_p", "seed", "thinking", "stream", "retries"):
        require(final["configuration"]["generation"][key] == config[key], key)
    require(final["configuration"]["eval_batch_size"] == config["concurrency"], "v21 batch size")
    groups = final["output_length_groups"]
    require(
        [(g["output_min"], g["output_max"]) for g in groups]
        == [(1, 1024), (1025, 4096), (4097, 16384), (16385, config["max_tokens"])],
        "output length intervals",
    )
    correct = items = tokens = 0
    for group in groups:
        count = group["stopped"]
        require(0 <= group["correct"] <= count, "length group credits")
        require(
            group["output_min"] * count <= group["output_tokens"] <= group["output_max"] * count,
            "length group tokens",
        )
        correct += group["correct"]
        items += count
        tokens += group["output_tokens"]
    require(items == config["items"] == 198 and correct == final["reported_correct"], "v21 totals")
    return dict(totals), dict(
        items=items,
        correct=correct,
        wrong=items - correct,
        accuracy=correct / items,
        output_tokens=tokens,
    )


def recompute():
    lines = (ROOT / "results/trials.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    index = {r["id"]: r for r in rows}
    require(len(index) == len(rows) == 361, "missing or duplicate record")
    families = Counter(label.split("-", 1)[0] for label in index)
    topics = [r for r in rows if r["id"].startswith("topic-")]
    notes = [key for r in topics for key in r["record_ids"]]
    require(len(notes) == len(set(notes)) == 710, "missing or duplicate observation")
    require(all(len(r["record_ids"]) == r["records"] for r in topics), "topic membership")
    trees = read("patch/lineage.json")["trees"]
    by_version = {}
    parent = None
    for tree in trees:
        require(
            tree["parent"] == parent and tree["file_count"] == tree["matched_files"],
            "reconstruction chain",
        )
        parent = tree["version"]
        by_version[parent] = tree["tree_sha256"]
    require(len(set(by_version.values())) == len(trees) == 22, "source coverage")
    require(all(t["file_count"] == 5304 for t in trees), "incomplete source tree")
    variants = {
        "final": "v21",
        "v22": "v22",
        "v22b": "v22",
        "v22c": "v22",
        "v22e": "v22",
        "v23e": "v23",
    }
    require(sum("tree_sha256" in r["configuration"] for r in rows) == 57, "source links")
    for row in rows:
        cfg = row["configuration"]
        family = row["id"].split("-", 1)[0]
        if family == "launch" or (family == "eval" and cfg.get("candidate")):
            require("tree_sha256" in cfg, row["id"])
        if "tree_sha256" not in cfg:
            continue
        version = {
            "launch": cfg.get("version"),
            "eval": cfg.get("candidate"),
            "history": variants.get(cfg.get("variant")),
            "diagnostics": "v21",
        }.get(family)
        require(version in by_version and by_version[version] == cfg["tree_sha256"], row["id"])

    plan = read("plan/effective.json")
    evaluations, gpqa = evaluation_stats(
        [r for r in rows if r["id"].startswith("eval-")], plan["v21"]
    )
    launch = index["launch-final"]["configuration"]
    for flag, field in (
        ("max-model-len", "context"),
        ("capture_sizes", "capture_sizes"),
        ("dspark_tokens", "dspark_tokens"),
    ):
        require(launch[flag] == plan["v21"][field], "v21 settings")
    load = index["load-v21"]
    require(sum(load["finishes"].values()) == load["requests"] >= load["peak"], "load count")
    require(0 < load["at_peak"] <= load["samples"], "load samples")
    context = {}
    for name in ("E022", "E029", "I073", "I074"):
        row = index["history-" + name]
        usage = row["usage"]
        cfg = row["configuration"]
        require(cfg["dspark"] == (0 if name.startswith("E") else 5), "DSpark scope")
        if name == "I074":
            require(
                row["status"] == "interrupted"
                and all(
                    usage[k] is None
                    for k in ("prompt_tokens", "completion_tokens", "total_tokens", "finish_reason")
                ),
                "missing final usage",
            )
        else:
            require(
                row["status"] == "completed" and usage["finish_reason"] in ("length", "stop"), name
            )
            require(
                usage["prompt_tokens"] + usage["completion_tokens"]
                == usage["total_tokens"]
                <= cfg["max-model-len"],
                name,
            )
        context[name] = {
            "dspark": cfg["dspark"],
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "total_tokens": usage["total_tokens"],
            "finish_reason": usage["finish_reason"],
        }

    runs = {k: r["timing"] for k, r in index.items() if "timing" in r}
    single = [x for k, x in runs.items() if k.removeprefix("perf-") not in POOLS]
    require(len(single) == 10 and all(x["observations"] == 128 for x in single), "timing runs")
    for pool, pair in POOLS.items():
        key = "perf-" + pool
        source_keys = ["perf-" + name for name in pair]
        config = index[key]["configuration"]
        require(config["sources"] == source_keys, key)
        for source in source_keys:
            require(index[source]["configuration"]["indexer"] == config["indexer"], key)
        require(runs[key]["observations"] == sum(runs[k]["observations"] for k in source_keys), key)
    require(
        all(math.isfinite(x["tpot_p50_ms"]) and x["tpot_p50_ms"] > 0 for x in runs.values()),
        "invalid latency",
    )
    return {
        "campaign_verdict": "INCONCLUSIVE",
        "indexed_rows": len(rows),
        "record_types": dict(families),
        "notes": len(notes),
        "topics_by_decision": dict(Counter(x["conclusion"] for x in topics)),
        "reconstructed_sources": len(trees),
        "launch_states": dict(
            Counter(r["status"] for k, r in index.items() if k.startswith("launch-"))
        ),
        "evaluations": evaluations,
        "v21_gpqa_single_pass": gpqa,
        "separate_load": {k: load[k] for k in ("requests", "samples", "peak", "at_peak")},
        "context": context,
        "short_load_requests": sum(r["observations"] for r in single),
        "reported_medians": {
            k: {m: round(x[m], 4) for m in ("tpot_p50_ms", "ttft_p50_s")}
            for k, x in runs.items()
            if k.startswith("perf-F099.")
        },
    }


def verify():
    result = recompute()
    require(result == read("results/summary.json"), "index and retained summary differ")
    return result


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, sort_keys=True))
