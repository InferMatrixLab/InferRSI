"""Compare a host-only KV project and its reference on the same CPU workloads."""

import argparse
import difflib
import dis
import inspect
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import CodeType

from inferrsi.apps.integrations.stream_pool import host
from inferrsi.harness.evaluator._act_base import l0_gatekeeper
from inferrsi.harness.manager.stream_pool.admission import require
from inferrsi.harness.records.atomic_json import durable_write_json
from inferrsi.harness.records.stream_pool.receipts import content

if __package__:
    from . import kv_precheck, kv_scope, pressure, replay, task
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import kv_precheck
    import kv_scope
    import pressure
    import replay
    import task


SCOPE = (
    "vllm/v1/core/sched/scheduler.py",
    "vllm/v1/core/kv_cache_manager.py",
    kv_precheck.SOURCE,
    "vllm/v1/core/block_pool.py",
    "vllm/v1/core/kv_cache_utils.py",
)
GAPS = {"missing runner rows": "insufficient_coverage",
        "missing computed count": "insufficient_coverage",
        "batch limit exceeded": "insufficient_coverage", "stage_timeout": "stage_timeout"}


def host_modules(source, names):
    require(names and len(names) == len({Path(name).name for name in names}),
            "empty or ambiguous host modules")
    for name in names:
        path = Path(name)
        require(path.as_posix() == name and name.startswith("vllm/v1/core/")
                and path.suffix == ".py" and not path.stem.startswith("__")
                and all(part.isidentifier() for part in path.with_suffix("").parts)
                and (source / path).is_file(), "unexpected host module")
    return sorted(names)


def executable_lines(source, changed):
    """Intersect changed lines with executable function bodies, excluding import-time code."""
    lines = set()
    pending = [source if isinstance(source, CodeType)
               else compile(source, "<host>", "exec", dont_inherit=True)]
    while pending:
        code = pending.pop()
        pending.extend(value for value in code.co_consts if isinstance(value, CodeType))
        if code.co_flags & inspect.CO_OPTIMIZED:
            lines.update(line for offset, _, line in code.co_lines()
                         if line in changed and code.co_code[offset] != dis.opmap.get("RESUME"))
    return sorted(lines)


def admit(source, candidate, modules=SCOPE, *, targets=None):
    modules = host_modules(source, modules)
    project = candidate / "kv_cache"
    require(not candidate.is_symlink() and set(candidate.iterdir()) == {project}
            and not project.is_symlink() and project.is_dir(), "unexpected host project")
    expected = {project / Path(name).name for name in modules}
    require(set(project.iterdir()) == expected, "unexpected host files")
    originals, changes, changed_lines = {}, {}, {}
    for name in modules:
        path = project / Path(name).name
        require(not path.is_symlink() and path.is_file() and path.stat().st_nlink == 1,
                "aliased host source")
        before, after = (source / name).read_bytes(), path.read_bytes()
        originals[name] = before
        if before == after:
            continue
        relative = path.relative_to(candidate).as_posix()
        buckets = l0_gatekeeper.match_file_buckets(relative, l0_gatekeeper.DEFAULT_ROUTER_POLICY)
        require(buckets == ["R2_scheduler"], "ambiguous host route")
        diff = difflib.SequenceMatcher(None, before.splitlines(), after.splitlines(),
                                       autojunk=False)
        lines = {i for tag, _, _, start, end in diff.get_opcodes()
                 if tag != "equal" for i in range(start + 1, end + 1)}
        audit = l0_gatekeeper.scan_python_source(after.decode(), relative, lines)
        require(not any(f.severity == "BLOCK" for f in audit.findings), "unverified host edit")
        changes[name] = after
        if targets is not None:
            changed_lines[name] = lines
    request = source / "vllm/v1/request.py"
    compiled = kv_scope.validate_host(
        originals, changes, request_source=request.read_bytes() if request.is_file() else None,
    )
    for name, lines in changed_lines.items():
        if executable := executable_lines(compiled[name], lines):
            targets[name] = executable
    return changes


def workloads(spec):
    shared, release = kv_precheck.cases(spec)
    chunk, = task.scenarios("chunk", spec)
    cancel, = task.scenarios("cancel", spec)
    crowded = pressure.scenario(spec)
    serial = crowded | dict(id="serial", slots=1, capacity=spec["capacity"],
                            trigger="order", first="A")
    size = spec["block_size"]
    a, b = crowded["requests"].values()
    priority = serial | dict(id="priority", first="B",
                             requests={"A": a, "B": b | dict(priority=-1)})
    arrival = serial | dict(id="arrival", first="B", requests={
        "A": a, "B": b | dict(priority=0, arrival_time=0.5),
    })
    mixed = crowded | dict(id="mixed", trigger="mixed", capacity=spec["capacity"], budget=size)
    reuse = serial | dict(id="reuse", trigger="prefix_hit", requests={
        key: row | dict(prompt=[1] * size + [ord(key)])
        for key, row in crowded["requests"].items()
    })
    eviction = serial | dict(id="eviction", trigger="eviction", capacity=2, requests={
        "A": a | dict(prompt=a["prompt"] + [1]),
        "B": b | dict(prompt=b["prompt"] + [2]),
        "C": a | dict(prompt=a["prompt"] + [3], priority=2),
    })
    return [case | dict(allow_untriggered=True, physical=True)
            for case in (chunk, release, shared, cancel, priority, arrival, mixed, reuse,
                         eviction, *pressure.variations(spec), serial, crowded)]


def _boundary(final, original):
    """Treat an incomplete or inconsistent interaction trace as missing evidence."""
    observation = final.get("boundary")
    require(isinstance(observation, dict) and isinstance(observation.get("accepted"), dict),
            "missing interaction trace")
    require(observation.get("running_resets") == [], "unverified connector reset")
    require(observation.get("grammar_calls") == [], "unverified grammar interaction")
    if final.get("stage") in ("schedule", "output"):
        delivered = {key: tokens for key, tokens in final["outputs"].items() if tokens}
        require(content(observation["accepted"]) == content(delivered),
                "unverified output interaction")
        return
    require(observation.get("grammar_empty") is True, "unverified grammar interaction")
    reset = ["reset_connector_cache", "reset_cache"]
    expected = [
        [False, False, [], True], [True, False, reset, False],
        [False, True, [], True], [True, True, reset, True],
        [False, None, [], True], [True, None, ["reset_connector_cache"], True],
    ]
    require(content(observation.get("resets")) == content(expected), "unverified connector reset")
    if original is None:
        delivered = {key: tokens for key, tokens in final["outputs"].items() if tokens}
        require(content(observation["accepted"]) == content(delivered),
                "unverified reference interaction")
    else:
        require(content(observation) == content(original["boundary"]),
                "unverified output interaction")


def _covered(targets, reached):
    """Only an observed subset of the frozen targets can constitute a coverage gap."""
    require(isinstance(reached, dict) and reached.keys() == targets.keys(),
            "missing line observations")
    for path, numbers in reached.items():
        require(isinstance(numbers, list) and all(type(n) is int for n in numbers)
                and numbers == sorted(set(numbers)) and set(numbers) <= set(targets[path]),
                "invalid line observations")
    return reached == targets


def assess(cases, rows, reference=None, *, targets=None):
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
            if targets is not None:
                final = row["trace"][-1]
                if final["stage"] == "schedule":
                    outputs = next((e["outputs"] for e in reversed(row["trace"])
                                    if e.get("stage") == "output"), {})
                    final = final | {"outputs": outputs}
                _boundary(final, None)
            return "INCONCLUSIVE", GAPS[row["reason"]]
        if case["trigger"] not in row["coverage"]:
            require(row["verdict"] == "INCONCLUSIVE" and row["reason"] == "trigger not exercised",
                    "inconsistent trigger evidence")
            gap = "untriggered"
        else:
            require(row["verdict"] == "PASS", "inconsistent verdict")
        final = row["trace"][-1]
        original = reference[index]["trace"][-1] if reference is not None else None
        if targets is not None:
            _boundary(final, original)
        if original is not None and final["outputs"] != original["outputs"]:
            return "FAIL", "reference output mismatch"
    require(len(rows) == len(cases), "incomplete host replay")
    if rows[-2]["trace"][-1]["outputs"] != rows[-1]["trace"][-1]["outputs"]:
        return "FAIL", "preempted output mismatch"
    if targets is not None and not _covered(targets, rows[-1]["trace"][-1].get("reached")):
        gap = "insufficient_coverage"
    return ("INCONCLUSIVE", gap) if gap else ("PASS", "all host KV checks observed")


def evaluate(candidate, inputs, root, evidence, seconds):
    frozen, source, session = root / "frozen", root / "source", root / "session"
    profile = task.load(task.HERE / "profile.json", frozen)
    task.unpack(inputs / "vllm.tar.gz", source, profile)
    modules = profile["host_modules"]
    targets = {}
    changes = admit(source, candidate, modules, targets=targets)
    evidence["S0"] = dict(revision=profile["revision"], modules=modules,
                          changed=sorted(changes), targets=targets)
    files = sorted(set(profile["sources"]) | set(modules))
    (frozen / "model/host-modules.json").write_text(json.dumps(files))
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
                    files=files)

    def run(role, deadline=None):
        observation = evidence[role] = host.replay(
            inputs / "cpu", session, source, frozen / "pressure.py", frozen / "model",
            timeout, cases, expected, {"VLLM_TARGET_DEVICE": "cpu", "VLLM_LOGGING_LEVEL": "ERROR",
                                      "HF_HUB_OFFLINE": "1", "VLLM_USE_V2_MODEL_RUNNER": "0"},
            coverage_deadline=deadline,
        )
        return observation["observations"]["cases"]

    selection = frozen / "model/changed-lines.json"
    selection.write_text("{}")
    reference = run("reference")
    verdict, reason = assess(cases, reference, targets={})
    require(verdict == "PASS", "reference: " + reason)
    for name, data in changes.items():
        (source / name).write_bytes(data)
    selection.write_text(json.dumps(targets))
    return assess(cases, run("candidate", time.monotonic() + seconds), reference, targets=targets)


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
