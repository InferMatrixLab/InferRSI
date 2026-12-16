"""Audit redacted H3 traces with the standard library. Never execute a candidate."""

import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

SIZES = (1024, 4096, 8192, 16384)
PANEL = ("starter", "forbidden", "wrong", "partial", "patch-a", "patch-b", "duplicate")
MODES = ("cold", "resident")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def eligible(item):
    a, b = item["rel_l2"], item["cosine"]
    return finite(a) and finite(b) and 0 <= a <= 0.02 and 0.9998 <= b <= 1.00001


def score(row, seed, final):
    report = row["report"]
    if row["reason"] is not None:
        require(report is None and row["score"] is None, "scored rejection")
        return
    require(report["candidate_sha256"] == row["candidate_sha256"], "wrong measured source")
    require(report["task"] == "minimax-h3-dit-v1" and report["layers"] == 50
            and report["tp"] == 2 and report["gpu"].startswith("NVIDIA B300")
            and report["upstream"] == "24741961ebdbdd0e87daf54737ceedb3d74dc1d1"
            and report["backend"] == "CuDNNAttentionImpl" and report["cuda"] == "13.0"
            and report["torch"] == "2.11.0+cu130", "wrong workload or runtime")
    pairs = 6 if final else 2
    samples = report["rows"]
    require(len(samples) == len(SIZES) * pairs, "incomplete sweep")
    base, candidate = [], []
    for j, size in enumerate(SIZES):
        group = samples[j * pairs:(j + 1) * pairs]
        for i, r in enumerate(group):
            require(all(type(r[k]) is int for k in ("n", "trial", "seed"))
                    and (r["n"], r["trial"], r["seed"]) == (size, i, seed + size + i)
                    and r["order"] == ("BA" if i % 2 else "AB"), "wrong pairing")
            require(eligible(r), "failed numerical gate")
            require(all(finite(r[k]) and r[k] > 0 for k in ("baseline_ms", "candidate_ms")),
                    "invalid timing")
        base.append(median(r["baseline_ms"] for r in group))
        candidate.append(median(r["candidate_ms"] for r in group))
    require((base, candidate) == (report["baseline_ms"], report["latency_ms"]), "median mismatch")
    expected = math.prod(a / b for a, b in zip(base, candidate)) ** 0.25
    require(all(finite(r["score"]) and math.isclose(r["score"], expected, rel_tol=1e-10)
                for r in (report, row)), "score mismatch")


def dispatch(events, signature, reason):
    gate, *sweep, rollback = events
    require(gate["event"] == "block_gate" and eligible(gate) == (reason != "block_gate"),
            "inconsistent probe verdict")
    require(len(gate["witnesses"]) == len(gate["fp32"]) == 2, "missing probe rank")
    for rank, w in enumerate(gate["witnesses"]):
        require(type(w["rank"]) is int and w["rank"] == rank and w["hit"] is True
                and w["scope"] == "dispatch" and w["generation"] == 1
                and w["calls"] == 1 and w["sha256"] == signature, "missing dispatch witness")
    for item in gate["fp32"]:
        if item["finite"] is True:
            errors = [item[k] for k in ("abs_p50", "abs_p95", "abs_p99", "abs_max")]
            require(all(finite(v) and v >= 0 for v in errors) and errors == sorted(errors)
                    and finite(item["rel_l2"]) and item["rel_l2"] >= 0
                    and finite(item["cosine"]) and abs(item["cosine"]) <= 1.00001,
                    "invalid FP32 diagnostics")
        else:
            require(item["finite"] is False and reason == "block_gate", "nonfinite probe")
    require(rollback["event"] == "rollback" and len(rollback["ranks"]) == 2
            and all(v is True for v in rollback["ranks"]), "missing rollback")
    if reason == "numerical_gate":
        failed = sweep.pop()
        require(failed["event"] == "numerical_gate" and len(sweep) < len(SIZES)
                and failed["size"] == SIZES[len(sweep)] and failed["trial"] in (0, 1),
                "wrong failed size")
    else:
        require(len(sweep) == (0 if reason else len(SIZES)), "incomplete dispatch")
    for i, stage in enumerate(sweep):
        require(stage["event"] == "sweep_size" and stage["size"] == SIZES[i]
                and stage["pairs"] == 2, "wrong sweep receipt")


def trial(row, scope, epochs, jobs, cache):
    events = row["events"]
    require(len(events) >= 2, "missing trace")
    names = [e["event"] for e in events]
    times = [e["at"] for e in events]
    require(all(map(finite, times)) and times == sorted(times), "nonmonotonic clock")
    start, end = events[0], events[-1]
    signature, reason = row["candidate_sha256"], row["reason"]
    final = row["label"] == "final"
    mode = "cold" if final else row["mode"]
    seed = start["seed"]
    require(type(seed) is int and (100000 <= seed < 2**31 - 16390 if final else seed == 1101),
            "wrong seed offset")
    require(re.fullmatch("[0-9a-f]{64}", signature) and names[0] == "snapshot"
            and names[-1] == ("rejected" if reason else "completed") and end["reason"] == reason
            and all(e["candidate_sha256"] == signature and e["mode"] == mode
                    and e["seed"] == seed and e["final"] is final for e in (start, end)),
            "snapshot or terminal mismatch")
    require(finite(row["elapsed_s"]) and finite(end["elapsed_s"])
            and row["elapsed_s"] >= end["elapsed_s"] > 0
            and times[-1] - times[0] <= end["elapsed_s"] + 0.001, "invalid elapsed time")
    score(row, seed, final)
    if reason == "static_rejection":
        require(len(events) == 2, "execution after static rejection")
    elif mode == "cold":
        require(names[1:-1] == ["static_pass", "cold_start"]
                and reason in (None, "numerical_gate"), "unexpected cold execution")
    else:
        require(names[1:3] == ["static_pass", "queued"] and names[-2] == "resident_job",
                "missing queue stages")
        request = events[2]
        job, epoch = request["job"], request["epoch"]
        require(re.fullmatch(r"[0-9]+-[0-9a-f]{32}", job) and re.fullmatch("[0-9a-f]{32}", epoch)
                and job not in jobs and request["sha256"] == signature
                and epochs.setdefault(scope, epoch) == epoch, "wrong queue identity")
        jobs.add(job)
        if names[3] == "result_reused":
            require(names[3:-2] == ["result_reused"] and reason is None and signature in cache
                    and cache[signature] == (events[3]["origin"], row["report"]), "bad reuse")
        else:
            require(signature not in cache and reason in (None, "block_gate", "numerical_gate"),
                    "unexpected repeated dispatch or rejection")
            dispatch(events[3:-2], signature, reason)
            if reason is None:
                cache[signature] = job, row["report"]
    return seed


def validate(rows, summary, pins):
    groups = defaultdict(dict)
    for row in rows:
        scope = row["study"], row["visit"], row["mode"]
        require(scope[0] in ("panel", "search") and scope[2] in MODES
                and scope[1] in ((1, 2) if scope[0] == "panel" else (1,)), "unknown scope")
        require(row["label"] not in groups[scope], "duplicate trial")
        groups[scope][row["label"]] = row
    require([p["visit"] for p in summary["panel"]] == [1, 2], "missing visits")
    pairs = [[p[m]["devices"] for m in MODES] for p in summary["panel"]]
    require(pairs[0] == pairs[1][::-1] and len(set(pairs[0])) == 2, "device crossover")
    for p in summary["panel"]:
        a, b = p["cold_wall_s"], p["resident_wall_s"]
        require(finite(a) and finite(b) and min(a, b) > 0 and math.isclose(p["ratio"], a / b),
                "wrong panel ratio")
        for mode in MODES:
            require(("panel", p["visit"], mode) in groups, "missing arm")
            info = p[mode]
            require(math.isclose(info["finished_at"] - info["started_at"], p[mode + "_wall_s"]),
                    "wrong panel duration")
    sources = {"starter": pins["omni"]["starter/runtime/blocks.py"],
               "patch-a": pins["omni"]["evidence/pilot/astra/blocks.py"],
               "patch-b": pins["omni"]["evidence/pilot/inferrsi/blocks.py"]}
    sources["duplicate"] = sources["patch-b"]
    epochs, seeds, jobs = {}, {}, set()
    for scope, entries in groups.items():
        study, visit, mode = scope
        labels = PANEL if study == "panel" else ("round-1", "round-2", "round-3")
        trials = [key for key in labels if key in entries]
        require(set(entries) <= {*labels, "final"} and trials == list(labels[:len(trials)]),
                "unexpected labels or missing attempt")
        if study == "panel":
            require(len(entries) == 8 and entries["final"]["reason"] is None, "incomplete panel")
            meta = summary["panel"][visit - 1][mode]
            start = min(entries[k]["events"][0]["at"] for k in trials)
            end = max(entries[k]["events"][-1]["at"] for k in trials)
            require(meta["started_at"] <= meta["started_at"] + meta["startup_s"] <= start
                    <= end <= meta["finished_at"], "invalid panel wall time")
            require(max(summary["panel"][visit - 1][m]["finished_at"] for m in MODES)
                    <= entries["final"]["events"][0]["at"], "premature final")
        cache = {}
        for key in trials:
            item = entries[key]
            trial(item, scope, epochs, jobs, cache)
            if study == "panel":
                digest = item["candidate_sha256"]
                require(sources.setdefault(key, digest) == digest,
                        "changed panel source")
                reason = {"forbidden": "static_rejection", "partial": "numerical_gate",
                          "wrong": "block_gate" if mode == "resident" else "numerical_gate"}
                require(item["reason"] == reason.get(key), "wrong control classification")
                reused = any(e["event"] == "result_reused" for e in item["events"])
                require(reused == (mode == "resident" and key == "duplicate"), "unexpected reuse")
        if "final" in entries:
            final = entries["final"]
            seed = trial(final, scope, epochs, jobs, cache)
            require(seeds.setdefault((study, visit), seed) == seed, "unpaired final seed")
            valid = [entries[k] for k in trials if entries[k]["score"] is not None]
            if study == "search":
                valid.insert(0, {"score": 1.0, "candidate_sha256": sources["starter"]})
            winner = max(valid, key=lambda r: r["score"])
            require(all(entries[k]["events"][-1]["at"] <= final["events"][0]["at"]
                        for k in trials), "final started before selection")
            require(final["candidate_sha256"] == winner["candidate_sha256"], "wrong finalist")
            if study == "panel":
                require(meta["selected"] == winner["label"]
                        and meta["final_score"] == final["score"], "wrong selection summary")
    require(len(set(epochs.values())) == len(epochs), "worker reused across scopes")
    require(len(set(seeds.values())) == len(seeds), "final seed reused across visits")
    require(len(set(sources.values())) == 6, "panel controls share a source")
    counts = Counter(e["event"] for r in rows for e in r["events"])
    return {"trials": len(rows), "dispatches": counts["block_gate"],
            "reused": counts["result_reused"], "cold_starts": counts["cold_start"]}


def check_search(rows, summary):
    """Complete published campaigns must account for both native session histories."""
    selected = [row for row in rows if row["study"] == "search"]
    require(len(selected) == 8, "missing search trials")
    frozen, finals = [], []
    for mode in MODES:
        arm = summary["search"][mode]
        require(arm["state"] == "completed", "unfinished search")
        entries = {row["label"]: row for row in selected if row["mode"] == mode}
        require(set(entries) == {"round-1", "round-2", "round-3", "final"}, "incomplete search")
        timeline = arm["timeline"]
        times = [event["time"] for event in timeline]
        require(all(map(finite, times)) and times == sorted(times), "unordered timeline")
        stages = {event["event"]: event for event in timeline}
        stop = stages["frozen"]
        require(arm["search_s"] == stop["elapsed_s"] and 0 < arm["search_s"] <= 1800
                and abs(stop["time"] - stages["start"]["time"] - arm["search_s"]) < 0.1,
                "wrong search duration")
        frozen.append(stop["time"])
        for label, item in entries.items():
            stage = stages[label]
            require(stage["returncode"] == 0 and stage["started"] == item["started_at"]
                    and stage["time"] == item["finished_at"]
                    and stage["started"] <= item["events"][0]["at"]
                    and item["events"][-1]["at"] <= stage["time"]
                    and math.isclose(stage["time"] - stage["started"], item["elapsed_s"]),
                    "inconsistent session times")
            if label != "final":
                require(stage["time"] <= stop["time"], "late search attempt")
        final = entries["final"]
        finals.append(final["started_at"])
        require(final["reason"] is None and arm["winner"] == final["candidate_sha256"]
                and arm["final_score"] == final["score"], "wrong final summary")
    require(max(frozen) <= min(finals), "final before both selections froze")


def check(bundle):
    root = Path(bundle).resolve()
    manifest = json.loads((root / "results/retained-sha256.json").read_text(encoding="utf-8"))
    require({"results/summary.json", "results/trials.jsonl", "validator/sha256.json"}
            <= manifest.keys(), "incomplete manifest")
    for name, expected in manifest.items():
        path = (root / name).resolve()
        require(path.is_relative_to(root) and path.is_file(), "invalid retained path")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"changed file: {name}")
    rows = (root / "results/trials.jsonl").read_text(encoding="utf-8").splitlines()
    summary = json.loads((root / "results/summary.json").read_text(encoding="utf-8"))
    pins = json.loads((root / "validator/sha256.json").read_text(encoding="utf-8"))
    parsed = [json.loads(line) for line in rows]
    result = validate(parsed, summary, pins)
    check_search(parsed, summary)
    return result


if __name__ == "__main__":
    print(json.dumps(check(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parents[1])))
