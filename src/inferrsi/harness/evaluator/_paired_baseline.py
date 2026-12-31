"""Combine independent cold launches without pooling their potentially unequal windows."""

from datetime import datetime, timezone
from statistics import mean

from ..records import service_io
from . import _s4_matrix, project_objectives, s4, service


def verify_launch(directory, record, owner, commands, settings, protocol, *, operator_matches):
    """Bind the cold service and its clients to the frozen commands and lifetime."""
    def timestamp(key):
        value = datetime.strptime(owner[key], "%Y-%m-%dT%H:%M:%S.%fZ")
        return value.replace(tzinfo=timezone.utc).timestamp()

    execution = record["execution"]
    steps = {step["id"]: step for step in execution["steps"]}
    launch = steps["service"]
    start, end = timestamp("started_at"), timestamp("ended_at")
    workspace = directory / "workspace"
    if (len(steps) != len(execution["steps"]) or launch["status"] != "completed"
            or launch["owner_path"] != "service/owner.json" or launch["pid"] != owner["pid"]
            or owner["cwd"] != str(workspace) or owner["argv"] != commands["service"]
            or not launch["started_at"] <= start <= end <= launch["ended_at"]
            or launch["returncode"] != owner["returncode"]
            or owner["domain_empty"] is not True
            or execution.get("external_cleanup_verified") is not True):
        raise ValueError("Unverified cold service launch")
    clients = ["precheck", "ready", "stop"]
    clients.extend(key for key in steps if key.startswith(("warmup-", "measure-")))
    reference = service.quality_reference(
        "baseline", record.get("reference_kind"), settings["quality"],
    )
    if not operator_matches:
        skipped = ("measurement", "quality", "profile")
        if (list(steps) != ["precheck", "service", "ready", *skipped, "stop"]
                or any(steps[key]["status"] != "skipped"
                       or steps[key]["reason"] != "cold_operator_mismatch" for key in skipped)
                or execution["quality_score"] is not None or execution["profile"] is not None):
            raise ValueError("Unexpected work after a cold operator mismatch")
        s4.check_windows(directory, execution, {"warmups": 0})
    elif steps["quality"]["status"] == "skipped":
        probe_failure = (
            settings.get("verify_cold_operator") is True
            and steps["quality"]["reason"] == record["assessment"]["reason"]
            == "cold_operator_incorrect"
        )
        if not probe_failure and execution.get("failed_stage") != "median_ci":
            raise ValueError("Missing baseline quality measurement")
    elif not reference:
        clients.append("quality")
    elif steps["quality"].get("source") != "retained_baseline_reference":
        raise ValueError("Missing retained baseline reference")
    for name in clients:
        step = steps[name]
        command = commands[name.split("-")[0]]
        if step["argv"] != [arg.replace("{result}", step["result_path"]) for arg in command]:
            raise ValueError("Changed baseline client command")
        if name.startswith("measure-"):
            continue
        cwd = protocol if name == "quality" and _s4_matrix.builtin(settings) else workspace
        doc = service_io.read(service_io.safe_path(directory, f"execution/{name}/result.json"))
        s4.verify_client(directory, step, doc, cwd)
        if name == "stop" and (doc["status"] != "completed" or doc["cleanup_complete"] is not True):
            raise ValueError("Unverified baseline cleanup")


def merge(settings, first, second, *, legacy=False):
    def average(left, right):
        if left.keys() != right.keys():
            raise ValueError("Incompatible baseline metrics")
        return {key: mean((value, right[key])) for key, value in left.items()}

    values = average(first["values"], second["values"])
    result = {
        "values": values,
        "samples": {key: [first["values"][key], second["values"][key]] for key in values},
    }
    if "s4_e2e_ms" in first:
        result["s4_e2e_ms"] = average(first["s4_e2e_ms"], second["s4_e2e_ms"])
    if "s4" in settings["sampling"]:
        result["s4_groups"] = [
            average(left, right)
            for left, right in zip(first["s4_groups"], second["s4_groups"], strict=True)
        ]
    if "s4_e2e_ms" in result and (not legacy or "s4" in settings["sampling"]):
        for obj in settings["objectives"]:
            if obj["key"] == _s4_matrix.GEOMEAN_RATE:
                rate = _s4_matrix.geomean_rate(result["s4_e2e_ms"])
                if not obj["domain"]["min"] <= rate <= obj["domain"]["max"]:
                    raise ValueError("Merged S4 rate outside metric domain")
                values[obj["id"]] = rate
    return result


def confirmation(job, reference):
    return {
        **job, "kind": "baseline_launch", "reference_kind": "confirmation",
        "attempt_id": job["attempt_id"] + "-a2", "path": job["path"] + "/a2",
        "initial": reference,
    }


def failed(first, run, launch, cleaned):
    assessment = run["assessment"]
    if assessment["verdict"] == "PASS":
        assessment = service.service_assessment("INCONCLUSIVE", "unverifiable_paired_baseline")
    elif assessment["verdict"] != "INCONCLUSIVE":
        assessment = service.service_assessment("INCONCLUSIVE", assessment["reason"])
    return {
        **first, "measurements": None, "failed_launch": launch,
        "assessment": assessment,
        "cleanup_verified": cleaned or (
            run.get("cleanup_verified") is True
            and not any(step["id"] == "service" and step.get("pid") for step in run["steps"])
        ),
        "elapsed_seconds": first["elapsed_seconds"] + (
            run["elapsed_seconds"] if launch == "a2" else 0
        ),
    }


def verify_pair(first, second):
    a1, a2 = first["binding"], second["binding"]
    launches = [next(step for step in run["steps"] if step["id"] == "service")
                for run in (first, second)]
    identities = ("service_id", "run_id", "attempt_id")
    if (launches[0]["ended_at"] > launches[1]["started_at"]
            or any(not isinstance(a[k], str) or not a[k].strip()
                   for a in (a1, a2) for k in identities)
            or any(a1[k] == a2[k] for k in identities)
            or not service_io.same_json(a2, {**a1, **{k: a2[k] for k in identities}})):
        raise ValueError("Expected independent cold baseline launches under identical conditions")


def result(plan, first, second):
    if plan["baseline_rule"] not in s4.PAIRED_RULES:
        raise ValueError("Unknown paired baseline rule")
    verify_pair(first, second)
    settings = plan["evaluation_settings"]
    measurements = merge(settings, first["measurements"], second["measurements"],
                         legacy=plan["baseline_rule"] == "paired-service/v1")
    advisory = plan["baseline_rule"] not in s4.ATTAINABILITY_REQUIRED
    targets = project_objectives.measured_targets(
        settings, plan["target_review"], measurements, advisory=advisory,
    )
    eligible = any(row["exceeds_noise"] if advisory else row["decision"] == "supported"
                   for row in targets.values())
    assessment = (first["assessment"] if eligible
                  else service.service_assessment("INCONCLUSIVE", "unsupported_target"))
    return {
        **first, "assessment": assessment, "measurements": measurements,
        "elapsed_seconds": first["elapsed_seconds"] + second["elapsed_seconds"],
        "baseline": {
            "rule": plan["baseline_rule"], "a1": first["binding"], "a2": second["binding"],
            "measurements": measurements,
            "target_review": targets, "assessment": assessment,
        },
    }
