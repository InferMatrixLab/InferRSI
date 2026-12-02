"""Summarize the raw validator receipts and outer device/container observations."""

import hashlib
import json
import re
from pathlib import Path

from container import HBM, IDLE, command

LEGACY_AUDIT = Path(__file__).resolve().parents[1] / "audit_legacy.py"


def stable_allocator(output, cycles):
    paths = sorted(output.glob("resource-rank-*.jsonl"))
    if len(paths) != 4:
        return False
    for path in paths:
        samples = [json.loads(line) for line in path.read_text().splitlines()]
        restored = [
            (row["allocated_bytes"], row["reserved_bytes"])
            for row in samples
            if row["operation"] == "uninstall"
        ]
        if len(samples) != 2 * cycles or len(restored) != cycles or len(set(restored)) != 1:
            return False
    return True


def sparse_routing(evidence):
    sparse = evidence.get("optional_sparse", {})
    target = "ep_route_probe:received_expert"
    any_rank = sparse.get("any_rank", {}).get("details", {}).get("witnesses", {}).get(target, {})
    all_ranks = sparse.get("all_ranks", {}).get("details", {}).get("witnesses", {}).get(target, {})
    events = sparse.get("native_routing_evidence", [])
    return (
        sparse.get("complete") is True
        and any_rank.get("policy_satisfied") is True
        and all_ranks.get("policy_satisfied") is False
        and len(any_rank.get("ranks_hit", ())) == 1
        and any_rank.get("ranks_hit") == all_ranks.get("ranks_hit")
        and {event.get("phase") for event in events} == {"fixed_any", "fixed_all"}
        and all(event["native_received_tokens"] > 0 for event in events)
    )


def activation_fault(evidence, arm):
    proof = evidence.get("raw_worker_summary", {})
    injection = evidence.get("injection", {})
    return (
        proof.get("code") == proof.get("phase") == "in_doubt"
        and proof.get("endpoint_isolated") is True
        and proof.get("registered") is False
        and proof.get("canonical_restored") is True
        and proof.get("cache_cleared") is False
        and injection.get("mode") == arm.removeprefix("activation-")
        and injection.get("wrote_partial_code") is (arm == "activation-partial")
        and evidence.get("old_cleanup", {}).get("domain_empty") is True
    )


def check_case(root, suite, arm):
    def read(name):
        path = stage / name
        return path.read_text() if path.is_file() else ""

    stage = root / "results" / arm
    raw = stage / "output" / "evidence.json"
    if not raw.is_file() or not (stage / "runspec.json").is_file():
        return {"verified": False, "missing": True}
    data = raw.read_bytes()
    evidence = json.loads(data)
    spec = json.loads((root / "runspec.json").read_text())
    arm_spec = json.loads(read("runspec.json"))
    manifest = root / "input" / "manifest.json"
    card_count = len(spec["cards"])
    before = HBM.findall(read("memory-before.txt"))
    after = HBM.findall(read("memory-settled.txt"))
    is_legacy = suite == "legacy"
    checks = {
        "run_bound": arm_spec == {**spec, "arm": arm}
        and spec["profile"] == suite
        and manifest.is_file()
        and hashlib.sha256(manifest.read_bytes()).hexdigest() == spec["model_attestation_sha256"]
        and (evidence.get("lease_id") == spec["lease"] if is_legacy else evidence.get("arm") == arm)
        and (
            suite not in {"triton-eager", "triton-full"}
            or evidence.get("profile") == suite.removeprefix("triton-")
        ),
        "validator_completed": "failure" not in evidence
        and (is_legacy or evidence.get("complete") is True),
        "domain_empty": evidence.get("final_cleanup", {}).get("domain_empty") is True,
        "no_contended_device": not (stage / "foreign-process-observed").exists(),
        "device_idle": len(IDLE.findall(read("device-before.txt"))) == card_count
        and len(IDLE.findall(read("device-settled.txt"))) == card_count,
        "memory_restored": len(before) == card_count and before == after,
        "container_exit": read("container-exit.txt").strip() == "exited 0",
        "container_removed": read("container-cleanup.txt").strip() == "removed",
    }
    if suite == "aclgraph" and arm == "resource":
        checks["three_aclgraph_cycles_allocator_stable"] = stable_allocator(raw.parent, 3)
    if suite == "triton-full" and arm == "hot":
        checks["six_triton_swaps_allocator_stable"] = len(
            evidence.get("resource_cycles", ())
        ) == 6 and stable_allocator(raw.parent, 6)
    if suite == "triton-eager" and arm == "hot":
        checks["native_sparse_policy"] = sparse_routing(evidence)
    if is_legacy and arm.startswith("activation-"):
        checks["worker_activation_fault"] = activation_fault(evidence, arm)
    if arm != "hot" and (arm.startswith("cold-") or is_legacy):
        reference = stage.parent / "hot" / "output" / "evidence.json"
        checks["hot_reference_bound"] = (
            reference.is_file()
            and read("hot-reference.sha256").strip()
            == hashlib.sha256(reference.read_bytes()).hexdigest()
        )
    return {
        "verified": all(checks.values()),
        "revision": spec.get("revision"),
        "checks": checks,
        "evidence": str(raw.relative_to(root.parent)),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def audit(root, selected, *, filename):
    root.mkdir(parents=True, exist_ok=True)
    profile_revisions = {}
    for suite in selected:
        spec = root / suite / "runspec.json"
        revision = json.loads(spec.read_text()).get("revision") if spec.is_file() else None
        profile_revisions[suite] = (
            revision
            if isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", revision)
            else None
        )
    revisions = set(profile_revisions.values())
    revision = next(iter(revisions)) if len(revisions) == 1 else None
    cases = {
        f"{suite}/{arm}": check_case(root / suite, suite, arm)
        for suite, arms in selected.items()
        for arm in arms
    }
    legacy = None
    if (
        revision is not None
        and "legacy" in selected
        and len(selected["legacy"]) == 9
        and all(cases[f"legacy/{arm}"]["verified"] for arm in selected["legacy"])
    ):
        result = command("python3", str(LEGACY_AUDIT), str(root / "legacy"), check=False)
        if result.returncode == 0:
            (root / "legacy-audit.json").write_text(result.stdout)
            legacy = True
        else:
            (root / "legacy-audit-error.txt").write_text(result.stderr)
            legacy = False
    count = sum(case["verified"] for case in cases.values())
    passed = (
        revision is not None
        and count == len(cases)
        and all(case.get("revision") == revision for case in cases.values())
        and legacy is not False
    )
    report = {
        "verified": passed,
        "revision": revision,
        "profile_revisions": profile_revisions,
        "verified_device_cases": count,
        "required_device_cases": len(cases),
        "legacy_cross_arm_audit": legacy,
        "cases": cases,
    }
    (root / filename).write_text(json.dumps(report, indent=2) + "\n")
    return passed
