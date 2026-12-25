"""Reconstruct a single synthetic selection and compare the independent receipts."""

from ...records.stream_pool.receipts import content, identifier
from .controller import replay
from .final_evidence import NOTICE, require


def select(source, idle, selection_id, eligible):
    job = source["job"]
    slot = {"slot_id": job["slot_id"], "slot_generation": job["slot_generation"]}
    script = {
        "pool_id": job["pool_id"],
        "slots": [{**slot, "root": job["root"]},
                  {"slot_id": "B", "slot_generation": 1, "root": str(idle.resolve())}],
        "events": [],
    }
    protocol = identifier(job, "protocol_id")
    if eligible:
        operation = {**slot, "operation_id": job["operation_id"],
                     "attempt_id": source["result"]["attempt_id"],
                     "source_revision": job["revision"]}
        script["events"].extend([
            {**operation, "event_kind": "reserve"},
            {**operation, "event_kind": "quality", "event_id": "synthetic-qualification",
             "stage_seq": 1, "assessment": {"verdict": "PASS", "eligible": True}},
            {**operation, "event_kind": "cleanup", "event_id": "round-cleanup",
             "stage_seq": 1, "cleanup_verified": source["result"]["cleanup_verified"]},
        ])
    script["events"].append({**slot, "event_kind": "select_final", "selection_id": selection_id,
                             "final_protocol": protocol})
    projection = replay(script)
    expected = ["reserved", "recorded", "settled", "selected"] if eligible else ["no_candidate"]
    require(projection["outcomes"] == expected, "selection_failed")
    return script, projection


def match(record, row, binding, actual):
    """Use observed revisions, even when the native and pool receipts disagree."""
    script = record["script"]
    target = record["selection"]
    ready = next((s.get("result") or {} for s in row["execution"]["steps"]
                  if s["id"] == "ready"), {})
    revisions = (ready.get("loaded_revision"), row["revision"], binding["revision"],
                 actual["revision"])
    revision = next((v for v in revisions if v and v != target["revision"]), row["revision"])
    protocol = (actual["final_protocol"] if row["protocol_path"] == target["protocol_path"]
                else row["protocol_path"])
    event = {
        "event_kind": "final", "selection_id": target["selection_id"],
        "slot_id": actual["slot_id"], "slot_generation": actual["slot_generation"],
        "event_id": target["final_operation_id"], "attempt_id": row["attempt_id"],
        "candidate_revision": revision, "final_protocol": protocol,
    }
    final_script = {**script, "events": [*script["events"], event]}
    record["projection"] = replay(final_script)
    record["final_event"] = event
    return record["projection"]["outcomes"][-1]


def valid_manifests(manifests):
    """Both private roles require distinct nonempty inputs frozen before dispatch."""
    for role in ("L3", "L4"):
        manifest = manifests[role]
        identifier(manifest, "manifest_id")
        samples = manifest["samples"]
        if not (manifest["notice"] == NOTICE and manifest["role"] == role
                and isinstance(samples, list) and samples
                and all(isinstance(item, str) and item for item in samples)
                and len(set(samples)) == len(samples)):
            return False
    quality, hidden = manifests["L3"], manifests["L4"]
    return (quality["manifest_id"] != hidden["manifest_id"]
            and set(quality["samples"]).isdisjoint(hidden["samples"])
            and identifier(quality, "scorer") and identifier(quality, "unit")
            and isinstance(quality["reference"], list)
            and len(quality["reference"]) == len(quality["samples"])
            and all(type(value) is int for value in quality["reference"])
            and all(identifier(hidden, key) for key in ("topology", "cache", "aggregation"))
            and hidden["comparisons"] == ["baseline", "parent", "candidate"]
            and isinstance(hidden["mask"], list) and len(hidden["mask"]) == len(hidden["samples"])
            and all(type(flag) is bool for flag in hidden["mask"]) and any(hidden["mask"]))


def independent_checks(record, actual, receipts):
    """Keep each role attributable to a frozen manifest and the observed execution."""
    checks = {}
    for role in ("L3", "L4", "return"):
        receipt = receipts.get(role)
        if not (isinstance(receipt, dict) and receipt.get("notice") == NOTICE
                and receipt.get("role") == role
                and content(receipt.get("target")) == content(actual)):
            checks[role] = "INCONCLUSIVE"
        elif role == "return":
            checks[role] = "PASS" if receipt.get("returned") is True else "INCONCLUSIVE"
        else:
            expected = record["manifests"][role]
            valid = (content(receipt.get("manifest")) == content(expected)
                     and content(receipt.get("samples")) == content(expected["samples"]))
            if role == "L4":
                valid = valid and receipt.get("revisions") == {
                    "baseline": actual["baseline_revision"], "parent": actual["parent_revision"],
                    "candidate": actual["revision"],
                }
            verdict = receipt.get("verdict")
            checks[role] = verdict if valid and verdict in ("PASS", "FAIL") else "INCONCLUSIVE"
    return checks
