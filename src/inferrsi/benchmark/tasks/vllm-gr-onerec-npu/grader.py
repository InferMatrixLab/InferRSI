# SPDX-License-Identifier: Apache-2.0
"""CPU-only validation of the retained OneRec measurements."""

import gzip
import hashlib
import json
import math
import re
import statistics
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HELPERS = ("artifacts.py", "metrics.py", "summary.py")
FROZEN = any((ROOT / name).is_file() for name in HELPERS)
if FROZEN:
    if not all((ROOT / name).is_file() for name in HELPERS):
        raise ValueError("Incomplete frozen OneRec helpers")
    import artifacts
    import metrics
    import summary
else:
    from inferrsi.benchmark import artifacts, metrics, summary

atomic_write_json = artifacts.atomic_write_json
sha256 = artifacts.sha256
read_metric = metrics.read_metric

SHAPES = [[b, n] for n in (128, 1024) for b in (1, 4, 8)]
ARMS = ("baseline", "candidate")
METRIC = "metrics.cycle_ms"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _unique(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), "Duplicate evidence key")
    return data


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f, object_pairs_hook=_unique)


def slots(pairs):
    for i in range(pairs):
        for arm in ARMS if i % 2 == 0 else reversed(ARMS):
            yield f"{i + 1:03d}-{arm}", arm


def protocol():
    """Bind standalone and session measurements to the same task and helper sources."""
    names = (
        "benchmark.py",
        "baseline.py",
        "grader.py",
        "worker.py",
        "task.json",
        "optimization.py",
    )
    files = {name: sha256(ROOT / name) for name in names}
    for module in (artifacts, metrics, summary):
        path = Path(module.__file__).resolve()
        require(not FROZEN or path.parent == ROOT, "Expected a frozen OneRec helper")
        files[path.name] = sha256(path)
    return files


def _source_files(root):
    package = root / "vllm_gr"
    require((package / "__init__.py").is_file(), "Expected a vLLM-GR source checkout")
    require(not package.is_symlink(), "Expected a local package")
    files = {}
    for path in sorted(package.rglob("*")):
        require(not path.is_symlink(), "Linked sources are unsupported")
        if path.is_file() and "__pycache__" not in path.parts:
            files[path.relative_to(package).as_posix()] = (
                path.stat().st_mode & 0o111,
                sha256(path),
            )
    return files


def _fingerprint(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def source_hash(root):
    return _fingerprint(_source_files(root))


def checked_sources(baseline, candidate):
    """Allow A/A controls and changes to Ascend implementation files only."""
    left, right = _source_files(baseline), _source_files(candidate)
    for name in left.keys() | right.keys():
        if left.get(name) != right.get(name):
            require(
                name in right
                and name.startswith("platforms/npu/")
                and name.endswith(".py")
                and right[name][0] == left.get(name, (0,))[0],
                f"Unexpected change outside NPU Python scope: {name}",
            )
    return {"baseline": _fingerprint(left), "candidate": _fingerprint(right)}


def _number(counters, key):
    value = counters.get(key)
    require(type(value) is int and value >= 0, f"Missing or invalid graph counter: {key}")
    return value


def _has_shape(rows, shape):
    """Require exact field types so True and 1.0 cannot stand in for batch size 1."""
    return isinstance(rows, list) and any(
        row == shape and all(type(v) is type(w) for v, w in zip(row, shape, strict=True))
        for row in rows
    )


def _counters(stats, batch, length):
    size = batch * length
    require(isinstance(stats, dict), "Missing graph snapshot")
    require(
        stats.get("mode") == "acl_graph" and stats.get("decode_mode") == "xllm",
        "Expected ACL graph and xLLM Decode",
    )
    bounds = stats.get("gr_prefill_kv_bounds")
    require(
        _has_shape(stats.get("decode_shapes"), [batch, 128])
        and _has_shape(stats.get("prefill_shapes"), ["TND", size, 0])
        and _has_shape(stats.get("gr_prefill_captures"), [size, batch])
        and isinstance(bounds, dict)
        and _number(bounds, f"{size}:{batch}") >= length,
        "Missing required graph or KV bound",
    )
    replays = stats.get("replays")
    require(
        isinstance(replays, dict) and {"TND", "decode", "BSND"} <= replays.keys(),
        "Missing replay counters",
    )
    counters = {k: _number(stats, k) for k in ("misses", "fallbacks", "full_dispatches")}
    counters.update({f"replays.{k}": _number(replays, k) for k in replays})
    return counters


def graph(case, batch, length):
    """Check every interval, even if an earlier one already missed its replay."""
    expected = {"replays.TND": 1, "replays.decode": 2, "full_dispatches": 2}
    left = _counters(case.get("before"), batch, length)
    failure = changed = None
    for i, obs in enumerate(case["samples"]):
        where = f"b{batch}n{length} measured batch {i}"
        try:
            right = _counters(obs.get("graph_after"), batch, length)
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from exc
        require(left.keys() == right.keys(), f"{where}: inconsistent replay counters")
        for key, value in right.items():
            delta = value - left[key]
            require(delta >= 0, f"{where}: {key} counter reset")
            target = expected.get(key, 0)
            if delta == target:
                continue
            message = f"{where}: {key} increased by {delta}, expected {target}"
            if key in ("misses", "fallbacks") or delta < target:
                failure = failure or message
            else:
                changed = changed or message
        left = right
    require(case.get("after") == case["samples"][-1]["graph_after"], "Final graph snapshot differs")
    _counters(case["after"], batch, length)
    return failure, changed


def _validate_row(row):
    require(len(row) == 128, "Missing Beam candidates")
    seen = set()
    for seq, score in row:
        require(len(seq) == 5 and all(type(t) is int and t >= 0 for t in seq), "Invalid SID tokens")
        require(type(score) in (float, int) and math.isfinite(score), "Invalid Beam score")
        seen.add(tuple(seq))
    require(len(seen) == 128, "Duplicate Beam candidates")


def medians(raw, plan, reference):
    cases = raw["cases"]
    require(list(cases) == [f"b{b}n{n}" for b, n in SHAPES], "Incomplete or reordered workload")
    med = {}
    mismatch = failure = changed = None
    for batch, length in SHAPES:
        key = f"b{batch}n{length}"
        c = cases[key]
        for part, count, offset in (
            ("warmup", plan["warmup"], 0),
            ("samples", plan["samples"], plan["warmup"]),
        ):
            records = c[part]
            require(len(records) == count, f"Missing {part} measurements")
            for i, obs in enumerate(records):
                idx = offset + i
                require(
                    type(obs["i"]) is int
                    and obs["i"] == idx
                    and obs["inputs"] == plan["prompts"][key][idx]
                    and re.fullmatch("[0-9a-f]{64}", obs["inputs"]),
                    "Wrong input or order",
                )
                for field, n in (("raw_lengths", length - 1), ("effective_lengths", length)):
                    sizes = obs.get(field)
                    require(
                        sizes == [n] * batch and all(type(v) is int for v in sizes),
                        f"Wrong {field} in {key} {part} {idx}",
                    )
                require(
                    len(obs["ranked"]) == batch and re.fullmatch("[0-9a-f]{64}", obs["texts"]),
                    "Invalid batch or text digest",
                )
                metrics.validate_metric("ms", obs["ms"])
                for row in obs["ranked"]:
                    _validate_row(row)
                target = reference["cases"][key][part][i]
                if obs["ranked"] != target["ranked"] or obs["texts"] != target["texts"]:
                    mismatch = mismatch or f"SID, score or text mismatch in {key} {part} {idx}"
        missed, extra = graph(c, batch, length)
        failure = failure or missed
        changed = changed or extra
        med[key] = statistics.median(x["ms"] for x in c["samples"])
    return med, mismatch, failure, changed


def _exact_cycle(raw):
    """Use the decimal samples before either the median or the sum can round a tie."""
    return sum(
        statistics.median(Fraction(str(obs["ms"])) for obs in case["samples"])
        for case in raw["cases"].values()
    )


def _load_trial(directory, slot, arm, plan, digest):
    execution = read(directory / "execution.json")
    require(
        execution["status"] == "completed"
        and type(execution["returncode"]) is int
        and execution["returncode"] == 0
        and execution["cleanup_verified"] is True
        and execution["metric_error"] is None,
        f"Incomplete trial: {slot}",
    )
    result = read(directory / "result.json")
    data = directory / "observations.json.gz"
    require(result["sha256"] == sha256(data), f"Changed evidence: {slot}")
    raw = read(data)
    require(
        raw["slot"] == slot
        and raw["plan_sha256"] == digest
        and raw["source"] == plan["sources"][arm],
        f"Wrong trial identity: {slot}",
    )
    require(
        raw["env"]["inputs"] == plan["inputs"] and raw["opts"] == plan["options"],
        "Unplanned model, deployment or inputs",
    )
    env = raw["env"]
    versions = env.get("versions")
    require(isinstance(versions, dict), "Missing runtime versions")
    labels = [env.get("device"), env.get("cann")]
    labels.extend(
        versions.get(k) for k in ("vllm", "torch", "torch-npu", "transformers", "vllm-ascend")
    )
    require(all(isinstance(s, str) and s.strip() for s in labels), "Missing runtime identity")
    require(execution["metric"] == read_metric(result, METRIC), "Wrong execution metric")
    return raw, execution["metric"]


def assess(root, digest):
    path = root / "plan.json"
    require(sha256(path) == digest, "Plan digest mismatch")
    plan = read(path)
    require(plan["protocol"] == protocol() and plan["shapes"] == SHAPES, "Changed task files")
    require(
        all(type(plan[k]) is int and plan[k] >= 1 for k in ("pairs", "warmup", "samples"))
        and plan["pairs"] >= 2,
        "Incomplete measurement budget",
    )
    seen = set()
    previous = 0
    gate = plan["min_improvement_pct"]
    require(type(gate) in (int, float) and 0 <= gate < 100, "Invalid improvement threshold")
    mismatch = graph_failure = topology_change = None
    reference = None
    trials = {}
    cycles = {arm: [] for arm in ARMS}
    exact_cycles = {arm: [] for arm in ARMS}
    for slot, arm in slots(plan["pairs"]):
        raw, metric = _load_trial(root / "trials" / slot, slot, arm, plan, digest)
        require(
            raw["uid"] not in seen and previous < raw["start"] < raw["end"],
            "Reused or overlapping trials",
        )
        seen.add(raw["uid"])
        previous = raw["end"]
        if reference is None:
            reference = raw
        require(raw["env"] == reference["env"], "Different runtime or device")
        try:
            per_shape, different, missed, extra = medians(raw, plan, reference)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"{slot}: invalid evidence: {exc}") from exc
        if arm == "baseline" or plan["sources"]["baseline"] == plan["sources"]["candidate"]:
            problem = different or missed or extra
            require(not problem, f"Unstable baseline: {slot}: {problem}")
        if different:
            mismatch = mismatch or f"{slot}: {different}"
        if missed:
            graph_failure = graph_failure or f"{slot}: {missed}"
        if extra:
            topology_change = topology_change or f"{slot}: {extra}"
        cycle = math.fsum(per_shape.values())
        require(cycle == metric, "Recorded cycle differs from samples")
        cycles[arm].append(cycle)
        exact_cycles[arm].append(_exact_cycle(raw))
        trials[slot] = {"cycle_ms": cycle, "p50_ms": per_shape, "init_s": raw["init"]}
    if mismatch or graph_failure:
        return {
            "verdict": "FAIL",
            "quality_passed": not mismatch,
            "graph_passed": not (graph_failure or topology_change),
            "error": mismatch or graph_failure,
        }
    require(not topology_change, f"Replay topology changed, freeze and rerun: {topology_change}")
    ratios = [summary.paired_ratio(a, b) for a, b in zip(*cycles.values(), strict=True)]
    require(None not in ratios, "Invalid paired metric")
    improvements = [100 * (a - b) / a for a, b in zip(*exact_cycles.values(), strict=True)]
    speedup = summary.median_ratio(ratios)
    control = plan["sources"]["baseline"] == plan["sources"]["candidate"]
    improved = not control and min(improvements) > Fraction(str(gate))
    calls = len(SHAPES) * plan["samples"] * plan["pairs"]
    return {
        "verdict": "PASS" if improved else "FAIL",
        "control": control,
        "quality_passed": True,
        "graph_passed": True,
        "speedup": speedup,
        "median_reduction_pct": 100 * (1 - 1 / speedup),
        "pair_reductions_pct": list(map(float, improvements)),
        "min_improvement_pct": gate,
        "per_arm": {
            "prefill_replays": calls,
            "decode_replays": 2 * calls,
            "fallbacks": 0,
            "requests": sum(b for b, _ in SHAPES) * plan["samples"] * plan["pairs"],
        },
        "trials": trials,
    }
