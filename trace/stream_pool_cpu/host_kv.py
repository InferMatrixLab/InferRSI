"""Compare a host-only KV project and its reference on the same CPU workloads."""

import argparse
import difflib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

from inferrsi.apps.integrations.stream_pool import host
from inferrsi.harness.evaluator._act_base import l0_gatekeeper
from inferrsi.harness.manager.stream_pool.admission import require
from inferrsi.harness.records.atomic_json import durable_write_json

if __package__:
    from . import kv_precheck, kv_scope, pressure, replay, task
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import kv_precheck
    import kv_scope
    import pressure
    import replay
    import task


SCOPE = {
    "vllm/v1/core/sched/scheduler.py": (
        "Scheduler", {"_get_local_prefix_cache_hit", "_reserve_prefill_lookahead",
                      "_make_cached_request_data"}, {"itertools", "CachedRequestData"},
    ),
    "vllm/v1/core/kv_cache_manager.py": (
        "KVCacheManager", {"prefix_cache_lookup_enabled", "free", "cache_blocks"}, set(),
    ),
    kv_precheck.SOURCE: (
        "SingleTypeKVCacheManager", {"allocate_new_blocks", "get_num_blocks_to_allocate",
                                     "pop_blocks_for_free", "free"}, set(),
    ),
    "vllm/v1/core/block_pool.py": (
        "BlockPool", {"get_cached_block", "get_new_blocks", "touch", "is_block_writable",
                      "get_num_free_blocks"}, {"make_block_hash_with_group_id", "ValueError"},
    ),
    "vllm/v1/core/kv_cache_utils.py": (
        "FreeKVCacheBlockQueue", {"popleft_n", "append_n", "prepend_n"}, set(),
    ),
}
GAPS = {"missing runner rows": "insufficient_coverage",
        "missing computed count": "insufficient_coverage",
        "batch limit exceeded": "insufficient_coverage", "stage_timeout": "stage_timeout"}


def admit(source, candidate):
    project = candidate / "kv_cache"
    require(not candidate.is_symlink() and set(candidate.iterdir()) == {project}
            and not project.is_symlink() and project.is_dir(), "unexpected host project")
    expected = {project / Path(name).name for name in SCOPE}
    require(set(project.iterdir()) == expected, "unexpected host files")
    changes = {}
    for name, (owner, methods, helpers) in SCOPE.items():
        path = project / Path(name).name
        require(not path.is_symlink() and path.is_file() and path.stat().st_nlink == 1,
                "aliased host source")
        before, after = (source / name).read_bytes(), path.read_bytes()
        if before == after:
            continue
        relative = path.relative_to(candidate).as_posix()
        buckets = l0_gatekeeper.match_file_buckets(relative, l0_gatekeeper.DEFAULT_ROUTER_POLICY)
        require(buckets == ["R2_scheduler"], "ambiguous host route")
        kv_scope.validate(before, after, owner=owner, allowed=methods, helpers=helpers)
        diff = difflib.SequenceMatcher(None, before.splitlines(), after.splitlines(),
                                       autojunk=False)
        lines = {i for tag, _, _, start, end in diff.get_opcodes()
                 if tag != "equal" for i in range(start + 1, end + 1)}
        audit = l0_gatekeeper.scan_python_source(after.decode(), relative, lines)
        require(not any(f.severity == "BLOCK" for f in audit.findings), "unverified host edit")
        changes[name] = after
    return changes


def workloads(spec):
    shared, release = kv_precheck.cases(spec)
    chunk, = task.scenarios("chunk", spec)
    crowded = pressure.scenario(spec)
    serial = crowded | dict(id="serial", slots=1, capacity=spec["capacity"],
                            trigger="order", first="A")
    return [case | {"allow_untriggered": True}
            for case in (chunk, release, shared, serial, crowded)]


def assess(cases, rows, reference=None):
    require(0 < len(rows) <= len(cases), "unexpected case count")
    gap = None
    for index, row in enumerate(rows):
        case = cases[index]
        require(row["case"] == case["id"], "unexpected case")
        if not row.get("drained"):
            require(index == len(rows) - 1, "case after stop")
            if row["verdict"] == "FAIL":
                return "FAIL", row["reason"]
            require(row["verdict"] == "INCONCLUSIVE" and row.get("reason") in GAPS,
                    row.get("reason", "incomplete host case"))
            return "INCONCLUSIVE", GAPS[row["reason"]]
        if case["trigger"] not in row["coverage"]:
            require(row["verdict"] == "INCONCLUSIVE" and row["reason"] == "trigger not exercised",
                    "inconsistent trigger evidence")
            gap = "untriggered"
        else:
            require(row["verdict"] == "PASS", "inconsistent verdict")
        if reference is not None:
            if row["trace"][-1]["outputs"] != reference[index]["trace"][-1]["outputs"]:
                return "FAIL", "reference output mismatch"
    require(len(rows) == len(cases), "incomplete host replay")
    if rows[-2]["trace"][-1]["outputs"] != rows[-1]["trace"][-1]["outputs"]:
        return "FAIL", "preempted output mismatch"
    return ("INCONCLUSIVE", gap) if gap else ("PASS", "all host KV checks observed")


def evaluate(candidate, inputs, root, evidence, seconds):
    frozen, source, session = root / "frozen", root / "source", root / "session"
    profile = task.load(task.HERE / "profile.json", frozen)
    task.unpack(inputs / "vllm.tar.gz", source, profile)
    changes = admit(source, candidate)
    evidence["S0"] = {"revision": profile["revision"], "changed": sorted(changes)}
    cases = workloads(json.loads((frozen / "scenarios.json").read_bytes()))
    evidence["cases"] = cases
    shutil.copyfile(frozen / "adapter.py", frozen / "model/adapter.py")
    shutil.copyfile(task.HERE / "pressure.py", frozen / "pressure.py")
    session.mkdir()
    (session / "marker").write_text(kv_precheck.NOTICE)
    timeout = profile["timeout_seconds"]
    require(0 < seconds < timeout, "invalid coverage budget")
    evidence["environment"] = replay.inventory(inputs, profile)
    evidence["controls"] = host.verify_isolation(inputs / "cpu", session, timeout)
    expected = dict(stage="loaded", cpu=True, torch=profile["torch"], python=profile["python"],
                    files=list(pressure.FILES))

    def run(role, deadline=None):
        observation = evidence[role] = host.replay(
            inputs / "cpu", session, source, frozen / "pressure.py", frozen / "model",
            timeout, cases, expected, {"VLLM_TARGET_DEVICE": "cpu", "VLLM_LOGGING_LEVEL": "ERROR",
                                      "HF_HUB_OFFLINE": "1", "VLLM_USE_V2_MODEL_RUNNER": "0"},
            coverage_deadline=deadline,
        )
        return observation["observations"]["cases"]

    reference = run("reference")
    verdict, reason = assess(cases, reference)
    require(verdict == "PASS", "reference: " + reason)
    for name, data in changes.items():
        (source / name).write_bytes(data)
    return assess(cases, run("candidate", time.monotonic() + seconds), reference)


def precheck(candidate, inputs, result, *, seconds=120, continue_on_coverage=False):
    raw = result.with_name("kv-observations.json")
    evidence = dict(notice=kv_precheck.NOTICE, S2="INCONCLUSIVE", reason="interrupted",
                    dispatch="stop", coverage_seconds=seconds)
    durable_write_json(raw, evidence)
    try:
        with tempfile.TemporaryDirectory() as directory:
            verdict, reason = evaluate(candidate, inputs, Path(directory), evidence, seconds)
    except Exception as error:
        evidence["reason"] = str(error) if isinstance(error, ValueError) else type(error).__name__
        if hasattr(error, "audit"):
            evidence["incomplete_run"] = error.audit
        durable_write_json(raw, evidence)
        return 2
    evidence.update(S2=verdict, reason=reason)
    if verdict == "INCONCLUSIVE":
        if not continue_on_coverage:
            durable_write_json(raw, evidence)
            return 2
        receipt = dict(status="completed", screening=verdict, dispatch="continue", reason=reason)
    else:
        receipt = dict(status="completed", passed=verdict == "PASS")
    if verdict != "FAIL":
        evidence["dispatch"] = "continue"
    durable_write_json(raw, evidence)
    durable_write_json(result, receipt)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--continue-on-coverage", action="store_true")
    args = parser.parse_args()
    sys.exit(precheck(**vars(args)))
