import hashlib
import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
names = (
    "hot",
    "cold-parent",
    "cold-candidate",
    "zero-witness",
    "config-variety",
    "graph-refusal",
    "fault-recovery",
)
spec = json.loads((root / "runspec.json").read_text())
expected_head = spec["revision"]
cases = {}
records = {}
request_ids = set()
transaction_ids = set()
for name in names:
    arm = root / "results" / name
    raw = (arm / "output" / "evidence.json").read_bytes()
    record = json.loads(raw)
    assert "failure" not in record, (name, record.get("failure"))
    records[name] = record
    capture = (arm / "device-window.txt").read_text()
    card_processes = set(re.findall(r"Process id:(\d+)", capture))
    owned_processes = set(re.findall(r"^\s*(\d+)\s+[^\s]+\s*$", capture, re.M))
    unattributed = card_processes - owned_processes
    checks = {
        "container_exit": (arm / "container-exit.txt").read_text().strip() == "exited 0",
        "container_removed": (arm / "container-cleanup.txt").read_text().strip() == "removed",
        "domain_empty": record["final_cleanup"]["domain_empty"] is True,
        "before_idle": "No process in device" in (arm / "device-before.txt").read_text(),
        "after_idle": "No process in device" in (arm / "device-after.txt").read_text(),
        "foreign_npu_processes": len(unattributed),
        "owned_npu_processes": len(card_processes & owned_processes),
    }
    for key in ("container_exit", "container_removed", "domain_empty", "before_idle", "after_idle"):
        assert checks[key], (name, key)
    assert not unattributed, (name, "foreign NPU processes", len(unattributed))
    assert checks["owned_npu_processes"] > 0, (name, "no sampled NPU worker")
    observed = record.get("startup", {}).get("worker", {}).get("device")
    if observed is not None:
        assert observed == "npu:0", (name, observed)
    for check in record["checks"].values():
        assert check["code"] == "ok" and check["details"]["completed"]
        assert check["details"]["request_id"] == check["operation_id"]
        assert check["identity"] == check["requested"]
        assert check["identity"]["instance_id"] and check["identity"]["activation_id"]
        assert check["identity"]["lease_id"] == record["lease_id"]
        assert check["participants"] == ["npu-0"] and check["schema_version"] == 1
        assert (
            check["operation_id"] not in request_ids
            and check["transaction_id"] not in transaction_ids
        )
        request_ids.add(check["operation_id"])
        transaction_ids.add(check["transaction_id"])
    hbm = {}
    for stage in ("before", "after"):
        report = (arm / f"memory-{stage}.txt").read_text()
        usage = re.search(r"HBM Usage Rate\(%\)\s*:\s*(\d+)", report)
        assert usage, (name, stage)
        hbm[stage] = int(usage[1])
    settled_file = arm / "memory-settled.txt"
    assert "No process in device" in (arm / "device-settled.txt").read_text()
    hbm["settled"] = int(re.search(r"HBM Usage Rate\(%\)\s*:\s*(\d+)", settled_file.read_text())[1])
    cases[name] = {"evidence_sha256": hashlib.sha256(raw).hexdigest(), **checks, "hbm_percent": hbm}

hot = records["hot"]
inputs = hot["inputs"]
attestation_sha = hashlib.sha256((root / "input" / "manifest.json").read_bytes()).hexdigest()
assert inputs["attestation_sha256"] == attestation_sha
assert len({r["owner"]["container_id"] for r in records.values()}) == len(names)
assert all(r["inputs"] == inputs and r["lease_id"] == hot["lease_id"] for r in records.values())
assert all(r["prompt"] == hot["prompt"] and r["max_tokens"] == 8 for r in records.values())


def details(record, name):
    return record["checks"][name]["details"]


def output(record, name):
    return details(record, name)["output"]


def value(item):
    return item["token_ids"], item["text"]


primary = hot["primary_target"]
second = hot["secondary_target"]
parent = output(hot, "parent")
candidate = output(hot, "candidate")
assert len(parent["token_ids"]) == 8 and len(candidate["token_ids"]) == 8
assert candidate["token_ids"] == [0] * 8
assert value(candidate) != value(parent)
for name in ("parent_repeat", "equivalent", "restored", "after_reset_state"):
    assert value(output(hot, name)) == value(parent), name
for target in (primary, second):
    assert details(hot, "chained_cross_module")["witnesses"][target]["calls"] > 0
for arm, check in (("cold-parent", "parent"), ("cold-candidate", "candidate")):
    cold = records[arm]
    assert cold["compared_candidate"] == check
    expected_source = (
        hot["parent_source_hashes"][primary.split(":")[0]]
        if check == "parent"
        else hot["candidate_sources"]["sample_visible"]
    )
    assert cold["compared_source_hash"] == expected_source
    assert value(output(cold, check)) == value(output(hot, check))
    assert (
        details(cold, check)["witnesses"][primary]["code_hash"]
        == details(hot, check)["witnesses"][primary]["code_hash"]
    )
zero = records["zero-witness"]
zero_generate = details(zero, "generate_with_unentered_target")["witnesses"]
assert zero_generate[primary]["calls"] > 0
miss = zero_generate["vllm_ascend.worker.v2.model_runner:NPUModelRunner.pool"]
assert miss["calls"] == 0 and miss["hit"] is False
assert all(w["calls"] == 0 for w in details(zero, "tokenize_control")["witnesses"].values())
assert output(zero, "tokenize_control")["internal_id"] is None
variety = records["config-variety"]
assert variety["install"]["details"]["prefix_cache_enabled"] is False
assert variety["install"]["details"]["prefix_cache_reset"] is False
assert len(output(variety, "multi_prompt_patched")["outputs"]) == 2
assert all(
    len(item["token_ids"]) == 8 for item in output(variety, "multi_prompt_patched")["outputs"]
)
assert records["graph-refusal"]["refused"]["code"] == "restart_required"
fault = records["fault-recovery"]
assert fault["expired"]["code"] == "in_doubt"
assert fault["old_cleanup"]["domain_empty"] is True
assert (
    fault["startup"]["worker"]["identity"]["instance_id"]
    != fault["startup_after_respawn"]["worker"]["identity"]["instance_id"]
)
assert value(output(fault, "after_respawn")) == value(parent)
assert any(
    item["reason"] == "late_receipt" and item.get("phase") == "committed"
    for item in fault["diagnostics"]
)
physical_by_arm = {arm: spec["cards"][0] for arm in names}
assert set(physical_by_arm) == set(names)
assert len({physical_by_arm[case] for case in ("hot", "cold-parent", "cold-candidate")}) == 1
summary = {
    "product_implementation_revision": expected_head,
    "replay_revision": expected_head,
    "device_assertions_verified": True,
    "physical_npu": physical_by_arm["hot"],
    "physical_by_arm": physical_by_arm,
    "logical_npu": 0,
    "arm_groups": 6,
    "containers": 7,
    "unique_check_requests": len(request_ids),
    "runtime_versions": inputs.get("versions", hot["versions"]),
    "image": inputs["oci_manifest"],
    "model_revision": inputs["model_revision"],
    "input_attestation_sha256": attestation_sha,
    "hot": {
        "primary_target": primary,
        "secondary_target": second,
        "primary_calls": details(hot, "chained_cross_module")["witnesses"][primary]["calls"],
        "secondary_calls": details(hot, "chained_cross_module")["witnesses"][second]["calls"],
        "parent_tokens": parent["token_ids"],
        "candidate_tokens": candidate["token_ids"],
    },
    "cases": cases,
}

if all(
    (root / "results" / arm / "output" / "evidence.json").is_file()
    for arm in ("activation-before", "activation-partial")
):
    supplemental = root
    supplemental_card = spec["cards"][0]
    supplemental_cases = {}
    container_ids = {record["owner"]["container_id"] for record in records.values()}
    for mode in ("before", "partial"):
        arm_name = "activation-" + mode
        arm = supplemental / "results" / arm_name
        raw_bytes = (arm / "output" / "evidence.json").read_bytes()
        case = json.loads(raw_bytes)
        proof = case["raw_worker_summary"]
        injection = case["injection"]
        assert "failure" not in case and case["inputs"] == inputs
        assert case["lease_id"] == hot["lease_id"]
        assert case["owner"]["container_id"] not in container_ids
        container_ids.add(case["owner"]["container_id"])
        assert case["old_cleanup"]["domain_empty"] is True
        assert case["final_cleanup"]["domain_empty"] is True
        assert (
            case["startup"]["worker"]["device"]
            == case["startup_after_respawn"]["worker"]["device"]
            == "npu:0"
        )
        assert case["startup"]["worker"]["pid"] == proof["worker_pid"] == injection["worker_pid"]
        assert (
            case["startup"]["worker"]["identity"]["instance_id"]
            != case["startup_after_respawn"]["worker"]["identity"]["instance_id"]
        )
        assert proof["code"] == proof["phase"] == case["injected_install"]["code"] == "in_doubt"
        assert proof["registered"] is proof["cache_cleared"] is False
        assert proof["endpoint_isolated"] is proof["canonical_restored"] is True
        assert injection["mode"] == mode and injection["wrote_partial_code"] is (mode == "partial")
        for name, check in case["checks"].items():
            assert check["code"] == "ok" and check["details"]["completed"]
            assert check["identity"] == check["requested"]
            assert check["details"]["request_id"] == check["operation_id"]
            assert (
                check["operation_id"] not in request_ids
                and check["transaction_id"] not in transaction_ids
            )
            request_ids.add(check["operation_id"])
            transaction_ids.add(check["transaction_id"])
            assert value(output(case, name)) == value(parent)
            assert (
                details(case, name)["witnesses"][primary]["code_hash"]
                == details(hot, "parent")["witnesses"][primary]["code_hash"]
            )
        assert (arm / "container-exit.txt").read_text().strip() == "exited 0"
        assert (arm / "container-cleanup.txt").read_text().strip() == "removed"
        for phase in ("before", "after", "settled"):
            assert "No process in device" in (arm / f"device-{phase}.txt").read_text()
        capture = (arm / "device-window.txt").read_text()
        device_processes = set(re.findall(r"Process id:(\d+)", capture))
        owned_processes = set(re.findall(r"^\s*(\d+)\s+[^\s]+\s*$", capture, re.M))
        assert device_processes and not device_processes - owned_processes
        hbm = {
            phase: int(
                re.search(
                    r"HBM Usage Rate\(%\)\s*:\s*(\d+)", (arm / f"memory-{phase}.txt").read_text()
                )[1]
            )
            for phase in ("before", "after", "settled")
        }
        assert hbm["before"] == hbm["settled"]
        supplemental_cases[arm_name] = {
            "worker": {key: val for key, val in proof.items() if key != "worker_pid"},
            "wrote_partial_code": injection["wrote_partial_code"],
            "evidence_sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "hbm_percent": hbm,
            "owned_npu_processes": len(device_processes),
            "container_removed": True,
            "old_domain_empty": True,
            "final_domain_empty": True,
            "respawned_output_matches_parent": True,
        }
    summary["supplemental_activation"] = {
        "physical_npu": supplemental_card,
        "cases": supplemental_cases,
        "fixture_sha256": {
            source_name: hashlib.sha256(
                (supplemental / "activation-fixture" / source_name).read_bytes()
            ).hexdigest()
            for source_name in ("sitecustomize.py", "run_activation_fault.py")
        },
    }
print(json.dumps(summary, indent=2, sort_keys=True))
