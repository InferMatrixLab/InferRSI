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
    from . import replay, task
else:
    # An isolated interpreter ignores the candidate workspace on PYTHONPATH.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import replay
    import task


SOURCE = "vllm/v1/core/single_type_kv_cache_manager.py"
OVERLAY = "kv_cache/single_type_kv_cache_manager.py"
# The frozen protocol owns enrollment. A candidate cannot nominate its own digest.
APPROVED = {
    "f4c75b0295f1a99e666c8faf2ea2d63764c0aa7da9cf9eb92f36a4ead4d4afe6",
    "5cec849d2b506a048426ad7e7c8b8944ef92a7dcf11e41040f94d439862fe095",
}
NOTICE = "Synthetic contract data, not a hardware result"


def cases(spec):
    """Exercise writes after a shared hit and an asymmetric release with one live reader."""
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


def evaluate(candidate, inputs, root, evidence, overlay):
    frozen = root / "frozen"
    profile = task.load(task.HERE / "profile.json", frozen)
    source = root / "source"
    task.unpack(inputs / "vllm.tar.gz", source, profile)
    evidence["S0"] = admission.admit_host_snapshot(
        source, candidate, SOURCE, APPROVED, overlay=OVERLAY if overlay else None,
    )
    evidence["S0"]["retained_file"] = OVERLAY if overlay else SOURCE
    session = root / "session"
    session.mkdir()
    (session / "marker").write_text(NOTICE)
    evidence["environment"] = replay.inventory(inputs, profile)
    evidence["controls"] = host.verify_isolation(
        inputs / "cpu", session, profile["timeout_seconds"]
    )
    scenarios = cases(json.loads((frozen / "scenarios.json").read_bytes()))
    run = evidence["run"] = observe(inputs, root, source, profile, scenarios,
                                    evidence["S0"]["candidate"])
    rows = run["observations"]["cases"]
    for scenario, row in zip(scenarios, rows, strict=True):
        admission.require(row["case"] == scenario["id"], "unexpected case")
        if row["verdict"] != "PASS":
            return row["verdict"], row["reason"]
        admission.require(scenario["trigger"] in row["coverage"], "trigger not exercised")
    return "PASS", "all KV checks observed"


def precheck(candidate, inputs, result, *, overlay=False):
    """Publish only conclusive booleans. Missing observations must not reject the candidate."""
    raw = result.with_name("kv-observations.json")
    evidence = {"notice": NOTICE, "S2": "INCONCLUSIVE", "reason": "interrupted"}
    durable_write_json(raw, evidence)
    try:
        with tempfile.TemporaryDirectory() as directory:
            verdict, reason = evaluate(candidate, inputs, Path(directory), evidence, overlay)
        evidence.update(S2=verdict, reason=reason)
    except Exception as error:
        # Preserve the failure before crossing the public service protocol boundary.
        evidence["reason"] = str(error) if isinstance(error, ValueError) else type(error).__name__
        if hasattr(error, "audit"):
            evidence["incomplete_run"] = error.audit
            if error.audit["timed_out"]:
                evidence["reason"] = "worker timeout"
    durable_write_json(raw, evidence)
    if evidence["S2"] not in {"PASS", "FAIL"}:
        return 2
    durable_write_json(result, {"status": "completed", "passed": evidence["S2"] == "PASS"})
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--kv-overlay", action="store_true")
    args = parser.parse_args()
    sys.exit(precheck(args.candidate, args.inputs.resolve(), args.result, overlay=args.kv_overlay))
