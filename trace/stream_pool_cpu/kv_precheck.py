"""Task-side KV admission for a retained vLLM package and an isolated CPU worker."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from inferrsi.apps.integrations.stream_pool import host
from inferrsi.harness.manager.stream_pool import admission
from inferrsi.harness.records.atomic_json import durable_write_json

if __package__:
    from . import kv_scope, replay, task
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import kv_scope
    import replay
    import task


SOURCE = "vllm/v1/core/single_type_kv_cache_manager.py"
OVERLAY = "kv_cache/single_type_kv_cache_manager.py"
NOTICE = "Synthetic contract data, not a hardware result"


def cases(spec):
    shared, = task.scenarios("shared", spec)
    release = shared | {"id": "release", "trigger": "shared_release"}
    first = shared["requests"]["A"]
    release["requests"] = shared["requests"] | {"A": first | {"tokens": first["tokens"][:1]}}
    return [shared, release]


def observe(inputs, root, source, profile, scenarios, digest):
    expected = dict(stage="loaded", cpu=True, torch=profile["torch"], python=profile["python"],
                    files=profile["sources"] | {SOURCE: digest})
    return host.replay(
        inputs / "cpu", root / "session", source, root / "frozen/adapter.py",
        root / "frozen/model", profile["timeout_seconds"], scenarios, expected,
        {"VLLM_TARGET_DEVICE": "cpu", "VLLM_LOGGING_LEVEL": "ERROR", "HF_HUB_OFFLINE": "1"},
    )


def collect(candidate, inputs, root, evidence, overlay):
    frozen = root / "frozen"
    profile = task.load(task.HERE / "profile.json", frozen)
    source = root / "source"
    task.unpack(inputs / "vllm.tar.gz", source, profile)
    evidence["S0"] = admission.admit_host_snapshot(
        source, candidate, SOURCE, kv_scope.validate, overlay=OVERLAY if overlay else None,
    )
    evidence["S0"]["revision"] = profile["revision"]
    evidence["S0"]["archive"] = profile["archive"]
    evidence["S0"]["retained_file"] = OVERLAY if overlay else SOURCE
    session = root / "session"
    session.mkdir()
    (session / "marker").write_text(NOTICE)
    evidence["environment"] = replay.inventory(inputs, profile)
    evidence["controls"] = host.verify_isolation(
        inputs / "cpu", session, profile["timeout_seconds"]
    )
    scenarios = cases(json.loads((frozen / "scenarios.json").read_bytes()))
    return scenarios, observe(inputs, root, source, profile, scenarios, evidence["S0"]["candidate"])


def evaluate(candidate, inputs, root, evidence, overlay):
    scenarios, evidence["run"] = collect(candidate, inputs, root, evidence, overlay)
    rows = evidence["run"]["observations"]["cases"]
    admission.require(rows and len(rows) <= len(scenarios), "unexpected KV case count")
    for index, row in enumerate(rows):
        scenario = scenarios[index]
        admission.require(row["case"] == scenario["id"], "unexpected case")
        if row["verdict"] != "PASS":
            admission.require(index + 1 == len(rows), "unexpected case after stop")
            if (row["verdict"] == "INCONCLUSIVE" and row.get("drained")
                    and len(rows) < len(scenarios)):
                return "INCONCLUSIVE", "incomplete KV replay"
            return row["verdict"], row["reason"]
        admission.require(row.get("drained"), "incomplete KV case")
        admission.require(scenario["trigger"] in row["coverage"], "trigger not exercised")
    admission.require(len(rows) == len(scenarios), "incomplete KV replay")
    return "PASS", "all KV checks observed"


def precheck(candidate, inputs, result, *, overlay=False):
    raw = result.with_name("kv-observations.json")
    evidence = {"notice": NOTICE, "S2": "INCONCLUSIVE", "reason": "interrupted"}
    durable_write_json(raw, evidence)
    try:
        with tempfile.TemporaryDirectory() as directory:
            verdict, reason = evaluate(candidate, inputs, Path(directory), evidence, overlay)
        admission.require(verdict in {"PASS", "FAIL", "INCONCLUSIVE"}, "unknown KV verdict")
        evidence.update(S2=verdict, reason=reason)
    except Exception as error:
        evidence["reason"] = str(error) if isinstance(error, ValueError) else type(error).__name__
        if hasattr(error, "audit"):
            evidence["incomplete_run"] = error.audit
            if error.audit["timed_out"]:
                evidence["reason"] = "worker timeout"
        durable_write_json(raw, evidence)
        return 2
    durable_write_json(raw, evidence)
    if verdict == "INCONCLUSIVE":
        return 2
    durable_write_json(result, {"status": "completed", "passed": verdict == "PASS"})
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--kv-overlay", action="store_true")
    args = parser.parse_args()
    sys.exit(precheck(args.candidate, args.inputs.resolve(), args.result, overlay=args.kv_overlay))
