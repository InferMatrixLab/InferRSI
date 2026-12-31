"""Validate the retained receipts that underlie service-reuse campaign decisions."""

from pathlib import Path

from ..records import service_io
from . import (
    _paired_baseline,
    _s4_diagnostic,
    _s4_isolated,
    _s4_matrix,
    _s4_review,
    _screening_evidence,
    median_ci,
    mixed_task,
    reference_guard,
    s4,
    service,
)

_COVERAGE_FLAG = "--continue-on-coverage"


def coverage_enabled(settings):
    argv = settings.get("commands", {}).get("precheck", ())
    return bool(argv) and argv[-1] == _COVERAGE_FLAG


def command_values(root, directory, plan, workspace, receipt):
    return {
        "python": plan["python"],
        "candidate": str(workspace),
        "baseline": str(root / plan["baseline_path"]),
        "service_receipt": str(receipt),
        "effective_config": str(directory / "effective-config.json"),
        "attempt_dir": str(directory),
    }


def expand_command(argv, values):
    for key, val in values.items():
        argv = [arg.replace("{" + key + "}", val) for arg in argv]
    return argv


def verify_coverage_process(root, directory, plan, job, execution):
    """Bind the retained precheck process to the same command at dispatch and settlement."""
    step, = (s for s in execution["steps"] if s["id"] == "precheck")
    path = service_io.safe_path(directory, "execution/precheck/execution.json")
    process = service_io.read(path)
    workspace, receipt = directory / "workspace", directory / "service.json"
    if "box" in execution:
        receipt = Path(step.get("service_receipt", receipt))
        if execution.get("evaluation_path") == "cold":
            workspace = (receipt.parent / "launch/workspace" if "service_receipt" in step
                         else Path(step["cwd"]))
    values = command_values(root, directory, plan, workspace, receipt)
    protocol = job.get("protocol_path", "frozen/protocol")
    values["protocol"] = str(service_io.safe_path(root, protocol))
    values["result"] = str(path.with_name("result.json"))
    argv = expand_command(plan["evaluation_settings"]["commands"]["precheck"], values)
    if (not service.service_client_completed(step, process)
            or process["cwd"] != str(workspace) or process["argv"] != argv
            or process["result_path"] != values["result"]):
        raise ValueError("Unverified coverage precheck process")
    return step


def coverage_dispatch(settings, receipt, binding):
    if not coverage_enabled(settings):
        return None
    gaps = ("untriggered", "insufficient_coverage", "stage_timeout")
    if not {"screening", "dispatch"}.intersection(receipt):
        if receipt.get("reason") in gaps or (
            receipt.get("status") == "candidate_failure"
            and receipt.get("passed", False) is not False
        ):
            raise ValueError("Conflicting precheck decision")
        return None
    if (set(receipt) != {"status", "screening", "dispatch", "reason"}
            or receipt["status"] != "completed" or receipt["screening"] != "INCONCLUSIVE"
            or receipt["dispatch"] != "continue"
            or receipt["reason"] not in gaps):
        raise ValueError("Invalid coverage continuation receipt")
    return {"attempt_id": binding["attempt_id"], "run_id": binding["run_id"],
            "reason": receipt["reason"]}


def service_short_check(plan, job):
    guard = plan.get("comparison", {}).get("reference_guard", {})
    if job["role"] == "candidate" or (
        job["role"] == "baseline"
        and job.get("reference_kind") not in ("parent", "stage_parent", "final_baseline")
    ):
        return guard.get("short_check")
    return None


def service_short_check_receipt(root, directory, check, job, execution):
    """Check the baseline probe's process record and the bound metric receipt."""
    step = next(item for item in execution["steps"] if item["id"] == "short-check")
    binding = execution["binding"]
    relative = "execution/short-check/result.json"
    document = None
    if step.get("cleanup_verified") is True and step["status"] == "completed":
        try:
            process = service_io.read(service_io.safe_path(
                directory, "execution/short-check/execution.json",
            ))
            result = service_io.read(service_io.safe_path(directory, relative))
            if (result.get("binding") == binding and process.get("status") == "completed"
                    and process.get("cleanup_verified") is True
                    and all(step.get(k) == v for k, v in process.items())):
                document = result
        except (OSError, ValueError):
            pass
    comparison = job["role"] == "candidate"
    ledger = job.get("reference_guard_before") or {}
    anchor = ledger.get("short_check_anchor", {}).get("value")
    reason, value, drift = reference_guard.evaluate_short_check_result(
        check, step["status"], document, anchor=anchor if comparison else None,
    )
    if comparison and anchor is None:
        reason = reference_guard.REFERENCE_CHECK_UNAVAILABLE
    return reason, {
        "value": value, "unit": check["unit"], "metric_key": check["metric_key"],
        "measured_at": step["ended_at"],
        "receipt_path": (directory / relative).relative_to(root).as_posix(),
        "binding": binding, "attempt_id": binding["attempt_id"],
        **({"current": value, "anchor": anchor, "drift_pct": drift,
            "max_drift_pct": check["max_drift_pct"]} if comparison else {}),
        **({"reason": reason} if reason else {}),
    }


def _guard_rejected(directory, execution, assessed, reason):
    return (reason in reference_guard.REFERENCE_BLOCK_REASONS
            and assessed["reason"] == reason and assessed["verdict"] == "INCONCLUSIVE"
            and not (directory / "service").exists()
            and all(step["id"] in ("precheck", "short-check") or step["status"] == "skipped"
                    for step in execution.get("steps", ())))


def service_reference_snapshot(reference):
    """Retain selection evidence. The source attempt owns its optional inline profile."""
    if not reference:
        return reference
    snapshot = dict(reference)
    snapshot.pop("profile", None)
    if snapshot.get("parent_reference_at_acceptance"):
        snapshot["parent_reference_at_acceptance"] = service_reference_snapshot(
            snapshot["parent_reference_at_acceptance"]
        )
    return snapshot


def service_choice(pending, execution):
    return {
        **({k: pending[k] for k in ("stage_id", "stage_protocol", "protocol_id")}
           if "stage_id" in pending else {}),
        "kind": pending.get("candidate_kind", (
            "candidate" if pending["role"] == "candidate" else "baseline"
        )),
        "attempt_id": pending["attempt_id"],
        "candidate_id": pending["candidate_id"],
        "path": pending["path"] + "/candidate",
        "revision": pending["revision"],
        "source_repo": pending.get("source_repo"),
        "conditions": pending["conditions"],
        "reference_epoch": pending["reference_epoch"],
        "effective_config_path": pending["path"] + "/effective-config.json",
        "measurements": execution["measurements"],
        **({"paired": True} if "baseline" in execution else {}),
        "quality_score": execution["quality_score"],
        **({"short_check_anchor": execution["short_check"]}
           if pending["role"] == "baseline" and "short_check" in execution else {}),
        "protocol_path": pending["protocol_path"],
        "binding": execution["binding"],
        "parent_reference_at_acceptance": (
            {
                key: value
                for key, value in pending["parent"].items()
                if key not in ("profile", "parent_reference_at_acceptance")
            }
            if pending.get("parent")
            else None
        ),
    }


def service_reference_cleanup(directory, result):
    """Check the native owner and stop receipts for this service launch."""
    try:
        binding = result["binding"]
        owner = service_io.read(service_io.safe_path(directory, "service/owner.json"))
        stop = service_io.read(service_io.safe_path(directory, "execution/stop/result.json"))
        return (
            result["cleanup_verified"] is True
            and owner["domain_empty"] is True
            and all(owner.get(k) == v for k, v in binding.items())
            and stop.get("binding") == binding
            and stop["cleanup_complete"] is True
        )
    except (KeyError, ValueError, OSError, TypeError, AttributeError):
        return False


def service_reference_result(root, directory, plan, job, result, *, operator=None):
    """Verify cleanup independently of the quality and performance receipts."""
    assessment = result.get("assessment") or {}
    if (isinstance(assessment, dict)
            and assessment.get("reason") == reference_guard.REFERENCE_CHECK_UNAVAILABLE):
        cleaned = (result.get("cleanup_verified") is True and not evaluation_reason(
            root, plan, {**job, "execution": result, "assessment": assessment},
            operator=operator,
        ))
        return cleaned, False
    cleaned = service_reference_cleanup(directory, result)
    performance_only = job.get("reference_kind") in ("parent", "final_baseline")
    valid = (
        cleaned
        and result.get("status") == "completed"
        and result.get("measurements") is not None
        and (performance_only or service_io.finite_number(result.get("quality_score")))
        and isinstance(assessment, dict)
        and assessment.get("verdict") in ("PASS", "FAIL")
        and assessment.get("reason") in (
            ("performance_reference_refreshed",) if performance_only else
            ("fixed_checks_satisfied", "quality_gate_not_met")
        )
        and not evaluation_reason(
            root, plan, {**job, "execution": result, "assessment": assessment},
            operator=operator,
        )
    )
    return cleaned, valid


def final_baseline_job(plan, final):
    return {
        **final, "role": "baseline", "candidate_id": "baseline", "reference_kind": "final_baseline",
        "attempt_id": final["attempt_id"] + "-baseline", "path": final["path"] + "/baseline",
        "source_repo": plan["working_candidate"], "revision": plan["baseline_revision"],
        "initial": None, "parent": None,
    }


def native_stage_request_ids(activation, stage_id, required, trusted, claimed, previous):
    """Match client response receipts with the serving process's completed requests."""
    if (
        not isinstance(claimed, list) or not isinstance(trusted, list)
        or len(claimed) != required or len(trusted) != required
        or not all(isinstance(row, dict) for row in (*claimed, *trusted))
    ):
        raise ValueError("incomplete native Box stage window or request attribution evidence")
    by_id = {
        row["request_id"]: row for row in claimed
        if isinstance(row.get("request_id"), str) and row["request_id"].strip()
    }
    if len(by_id) != required:
        raise ValueError("ambiguous native Box request identities in stage result")
    identity = activation["identity"]
    binding = {"stage_id": stage_id, "activation_id": identity["activation_id"]}
    if "modules" in activation:
        binding["artifact_id"] = activation["artifact_id"]
    ids = set()
    for row in trusted:
        request_id = row.get("request_id")
        matched = by_id.get(request_id) if isinstance(request_id, str) else None
        if (
            matched is None or request_id in ids or request_id in previous
            or row.get("generation") != identity["generation"]
            or any(row.get(key) != value or matched.get(key) != value
                   for key, value in binding.items())
        ):
            raise ValueError("stale or mismatched native Box request attribution evidence")
        ids.add(request_id)
    return ids


def _valid_annotation_writes(value):
    # Retained evidence is checked without importing a serving backend.
    write_sets = (
        ["class"], ["class", "cache"], ["class", "field"], ["class", "field", "cache"],
        ["class", "field", "constructor"], ["class", "field", "constructor", "cache"],
    )
    return isinstance(value, dict) and all(
        isinstance(module, str) and isinstance(fields, dict) and fields and all(
            isinstance(name, str) and name.count(".") == 1
            and all(part.isidentifier() for part in name.split(".")) and slots in write_sets
            for name, slots in fields.items()
        )
        for module, fields in value.items()
    )


def _box_ready(root, plan, record, execution, ready, receipt):
    box = execution["box"]
    activation = box["activation"]
    identity = activation["identity"]
    binding = execution["binding"]
    step = next(step for step in execution["steps"] if step["id"] == "service")
    owner = service_io.read(service_io.safe_path(root, step["owner_path"]))
    windows = box["drain_window_verification"]
    stages = windows["stages"]
    native_ranks = plan["box_round"].get("native_tensor_parallel_size")
    pd_ranks = plan["box_round"].get("pd_ranks")
    valid_pd_ranks = (
        isinstance(pd_ranks, dict)
        and bool(pd_ranks)
        and all(
            isinstance(name, str)
            and bool(name)
            and isinstance(info, dict)
            and set(info) == {"role", "ranks"}
            and info["role"] in ("prefill", "decode")
            and type(info["ranks"]) is int
            and info["ranks"] > 0
            for name, info in pd_ranks.items()
        )
        and any(info["role"] == "prefill" for info in pd_ranks.values())
        and any(info["role"] == "decode" for info in pd_ranks.values())
    )
    if native_ranks is not None and pd_ranks is not None:
        return False
    if pd_ranks is not None and not valid_pd_ranks:
        return False
    native_http = windows["mode"] == "native_vllm_pause"
    adapter = plan["box_round"].get("adapter")
    profile = plan["box_round"].get("registration")
    if plan["box_round"].get("enrollment_mode") == service_io.LOCAL_BOX_ROUND:
        if (not isinstance(adapter, dict)
                or box.get("enrollment_mode") != service_io.LOCAL_BOX_ROUND
                or "box_adapter" in plan["evaluation_settings"]):
            return False
        profile = adapter["id"]
    elif (adapter is not None
          and plan["evaluation_settings"]["box_adapter"].get("qualified_registration") != profile):
        return False
    if adapter is not None:
        install = box["install"]["details"]
        runtime_targets = install.get("runtime_targets")
        annotations = install.get("annotation_writes", {})
        witnesses = box["check"]["details"]["witnesses"]
        if (
            not native_http
            or (type(native_ranks) is not int and not valid_pd_ranks)
            or not isinstance(runtime_targets, dict)
            or not runtime_targets
            or not any(runtime_targets.values())
            or not _valid_annotation_writes(annotations)
            or not annotations.keys() <= runtime_targets.keys()
            or any(not targets and module not in annotations
                   for module, targets in runtime_targets.items())
            or box.get("runtime_targets") != runtime_targets
            or not all(
                witnesses.get(f"{module}:{target}", {}).get(
                    "policy_satisfied" if (valid_pd_ranks or native_ranks > 1) else "hit"
                ) is True
                for module, targets in runtime_targets.items() for target in targets
            )
        ):
            return False
    if pd_ranks is not None:
        workers = box.get("workers")
        check = box["check"]["details"]
        pd_processes = box.get("pd_processes")
        expected_slots = [
            (side, rank)
            for side, info in pd_ranks.items()
            for rank in range(info["ranks"])
        ]
        if (
            not native_http
            or not isinstance(workers, list)
            or len(workers) != len(expected_slots)
            or [(w.get("side"), w.get("rank")) for w in workers] != expected_slots
            or not isinstance(pd_processes, dict)
            or set(pd_processes) != set(pd_ranks)
            or any(
                not isinstance(proc, dict)
                or type(proc.get("pid")) is not int
                or proc["pid"] <= 0
                or type(proc.get("process_group_id")) is not int
                or proc["process_group_id"] <= 0
                or not isinstance(proc.get("workers"), list)
                or [(w.get("rank"), w.get("pid")) for w in proc["workers"]]
                != [(w.get("rank"), w.get("pid")) for w in workers if w.get("side") == side]
                for side, proc in pd_processes.items()
            )
            or box["check"]["code"] != "ok"
            or box["check"]["identity"] != identity
            or windows["control_plane"] != "native_http"
            or windows["check_transaction_id"] != box["check"]["transaction_id"]
            or check.get("witness_policy") != "all_ranks"
            or not check.get("kv_handoff_witness")
        ):
            return False
        pids = {worker.get("pid") for worker in workers}
        owner_pids = {proc["pid"] for proc in pd_processes.values()} | {owner["pid"]}
        if (
            len(pids) != len(expected_slots)
            or any(type(pid) is not int or pid <= 0 or pid in owner_pids for pid in pids)
            or any(
                check["participants"]
                .get(f"{worker['side']}/workers/rank0:{worker['rank']}", {})
                .get("pid")
                != worker["pid"]
                for worker in workers
            )
        ):
            return False
        if adapter is not None:
            switches = box.get("measurement_instrumentation")
            reset_items = box["evaluation_reset"]["details"]["reset_items"]
            if (
                not isinstance(switches, list)
                or len(switches) != len(workers)
                or any(
                    not isinstance(switch, dict)
                    or switch.get("side") != worker["side"]
                    or type(switch.get("rank")) is not int
                    or type(switch.get("pid")) is not int
                    or switch.get("enabled") is not False
                    or switch.get("identity") != identity
                    or type(switch["identity"]["generation"]) is not int
                    or switch.get("rank") != worker["rank"]
                    or switch.get("pid") != worker["pid"]
                    or switch.get("reset_items") != reset_items
                    for switch, worker in zip(switches, workers)
                )
            ):
                return False
    if native_ranks is not None:
        workers = box["workers"]
        check = box["check"]["details"]
        pids = {worker["pid"] for worker in workers}
        if (
            (not native_http and windows["mode"] != "native_admission_stage_ledger")
            or box["check"]["code"] != "ok" or box["check"]["identity"] != identity
            or (native_http and (
                windows["control_plane"] != "native_http"
                or windows["check_transaction_id"] != box["check"]["transaction_id"]
            ))
            or [worker["rank"] for worker in workers] != list(range(native_ranks))
            or len(pids) != native_ranks
            or any(type(pid) is not int or pid <= 0 or pid == owner["pid"] for pid in pids)
            or (native_ranks > 1 and check.get("witness_policy") != "all_ranks")
            or any(
                check["participants"][f"workers/rank{worker['rank']}"]["pid"] != worker["pid"]
                for worker in workers
            )
        ):
            return False
        if adapter is not None:
            switches = box.get("measurement_instrumentation")
            reset_items = box["evaluation_reset"]["details"]["reset_items"]
            if (
                not isinstance(switches, list) or len(switches) != len(workers)
                or any(
                    not isinstance(switch, dict)
                    or type(switch.get("rank")) is not int
                    or type(switch.get("pid")) is not int
                    or switch.get("enabled") is not False
                    or switch.get("identity") != identity
                    or type(switch["identity"]["generation"]) is not int
                    or switch.get("rank") != worker["rank"]
                    or switch.get("pid") != worker["pid"]
                    or switch.get("reset_items") != reset_items
                    for switch, worker in zip(switches, workers)
                )
            ):
                return False
    if not (
        activation["revision"] == record["revision"]
        and profile and activation["profile"] == profile
        and activation["loaded_revision"] == owner["revision"]
        and activation["loaded_root"] == ready["loaded_root"] == owner["cwd"]
        and binding["service_id"] == owner["service_id"]
        and binding["conditions"] == owner["conditions"]
        and ready["owner_pid"] == owner["pid"] == step["pid"]
        and service.service_ready(ready, revision=owner["revision"], pid=owner["pid"])
        and box["evaluation_reset"]["code"] == "ok"
        and box["evaluation_reset"]["identity"] == identity
        and windows["activation_id"] == identity["activation_id"]
        and (record["role"] != "candidate" or box["install"]["code"] == "ok")
    ):
        return False
    observed = set()
    steps = {item["id"]: item for item in execution["steps"]}
    settings = plan.get("evaluation_settings", {})
    sampling = settings.get("sampling", {})
    private_s4 = s4.request_level(sampling)
    measured = set()
    for stage in stages:
        name = stage["stage"]
        if name.startswith(("profile", "screening-")):
            continue
        audit = steps[name]["box_request_audit"]
        if s4.counted_load(sampling) and name.startswith("measure-"):
            if name in measured or steps[name]["status"] != "completed":
                return False
            measured.add(name)
            count = s4.request_count(sampling, receipt(name))
            if type(count) is not int or count <= 0:
                return False
            if native_http:
                for key, expected in (
                    ("requests_required", count), ("admitted_requests_delta", count),
                    ("completed_requests_delta", count), ("failed_requests_delta", 0),
                    ("in_flight", 0),
                ):
                    if (
                        type(stage.get(key)) is not int or type(audit.get(key)) is not int
                        or stage[key] != expected
                    ):
                        return False
                metrics = stage["metrics_delta"]
                if metrics is None:
                    if stage.get("counter_source") != "proxy_stage":
                        return False
                elif (
                    stage.get("counter_source") != "proxy_stage+metrics"
                    or type(metrics) not in (int, float) or metrics != count
                ):
                    return False
            elif stage["requests_verified"] != count:
                return False
        if native_http:
            if (
                audit != stage or stage["control_plane"] != "native_http"
                or stage["activation_id"] != identity["activation_id"]
                or stage["stage_id"] in observed
            ):
                return False
            observed.add(stage["stage_id"])
            if name == "quality" and receipt(name)["status"] == "candidate_failure":
                continue
            requests = stage["requests_required"]
            if (
                type(requests) is not int or requests <= 0 or stage["verified"] is not True
                or stage["completed_requests_delta"] < requests
                or (stage["metrics_delta"] is not None and stage["metrics_delta"] < requests)
            ):
                return False
            continue
        claimed = receipt(name)["box_requests"]
        if (
            audit["stage_id"] != stage["stage_id"]
            or stage["activation_id"] != identity["activation_id"]
            or stage["verified"] is not True
            or len(audit["requests"]) != stage["requests_verified"]
            or len(claimed) != stage["requests_verified"]
        ):
            return False
        if native_ranks is not None:
            try:
                observed.update(native_stage_request_ids(
                    activation, stage["stage_id"], stage["requests_verified"],
                    audit["requests"], claimed, observed,
                ))
            except ValueError:
                return False
            continue
        by_id = {trace["request_id"]: trace for trace in audit["requests"]}
        for request in claimed:
            request_id = request["request_id"]
            trace = by_id[request_id]
            expected = {**activation, "stage_id": stage["stage_id"], "request_id": request_id}
            if (
                request != expected or request_id in observed
                or any(trace.get(key) != value for key, value in expected.items())
            ):
                return False
            observed.add(request_id)
    required_phases = (
        ("measure", "quality")
        if adapter is None and _box_warmup_skipped(root, plan)
        else ("warmup", "measure", "quality")
    )
    required = {step["id"] for step in execution["steps"]
                if step["id"].split("-", 1)[0] in required_phases
                and step["status"] == "completed"}
    if private_s4 and _s4_matrix.builtin(settings):
        # The built-in gate reads measurement receipts and never calls the Box.
        if any(stage["stage"] == "quality" for stage in stages):
            return False
        required.discard("quality")
    return required <= {stage["stage"] for stage in stages}


def _box_warmup_skipped(root, plan) -> bool:
    box_round = plan.get("box_round")
    registration = box_round.get("registration") if isinstance(box_round, dict) else None
    try:
        data = service_io.read_verified_round_profile_data(root, registration)
    except (OSError, UnicodeError, TypeError, ValueError):
        return False
    return type(data.get("warmup_requests")) is int and data["warmup_requests"] == 0


def cold_operator_matches(settings, ready):
    if "verify_cold_operator" not in settings:
        return True
    match = ready.get("operator_match")
    lease = settings.get("cold_device_lease")
    if (settings["verify_cold_operator"] is not True or type(match) is not bool
            or not lease or settings["conditions"]["effective_config"]["lease"] != lease):
        raise ValueError("Unverified cold operator load")
    return match


def _stop_verified(root, execution, record, receipt, owner, ready):
    if execution.get("cleanup_verified") is not True:
        return False
    resident = execution.get("resident", {})
    if (execution.get("failed_stage") == "median_ci" and "s4_stop" not in execution
            and resident.get("state") == "absent"):
        box = execution["box"]
        if execution.get("evaluation_path") == "box":
            if record["assessment"]["verdict"] != "INCONCLUSIVE":
                return False
            active = box["activation"]["identity"]
            if any(resident[k] != active[k] for k in ("instance_id", "lease_id")):
                return False
        elif not box.get("cold_loaded"):
            return False
        launch, = (s for s in execution["steps"] if s["id"] == "service")
        owner = service_io.read(service_io.safe_path(root, launch["owner_path"]))
        return (
            "handoff" not in box and owner["domain_empty"] is True
            and resident["service_pid"] == owner["pid"] == ready["owner_pid"]
            and resident["service_id"] == owner["service_id"] == execution["binding"]["service_id"]
        )
    if execution.get("evaluation_path") == "box":
        # A hot round relinquishes the candidate while the service remains resident.
        box, resident = execution["box"], execution["resident"]
        handoff = box["handoff"]
        active = box["activation"]["identity"]
        restored = handoff["identity"]
        patch, stack = box["patch_id"], handoff["patch_stack"]
        installed, undo, reset = box["install"]["details"], box["uninstall"], box["idle_reset"]
        return (
            handoff["retained"] is False
            and handoff["revision"] == record["parent"]["revision"]
            and isinstance(stack, list) and patch not in stack
            and installed["patch_id"] == patch and installed["patch_stack"] == [*stack, patch]
            and undo["code"] == reset["code"] == "ok"
            and undo["details"]["removed_patch_ids"] == [patch]
            and undo["details"]["patch_stack"] == reset["details"]["patch_stack"] == stack
            and reset["identity"] == restored
            and all(restored[k] == undo["identity"][k] == active[k] == resident[k]
                    for k in ("instance_id", "lease_id"))
            and resident["service_pid"] == ready["owner_pid"]
            and resident["state"] == "idle_ready"
            and resident["service_id"] == execution["binding"]["service_id"]
        )
    return (
        execution.get("external_cleanup_verified") is True
        and owner.get("domain_empty") is True
        and receipt("stop").get("cleanup_complete") is True
    )


def _paired_reason(root, directory, plan, record, operator):
    if (record["revision"] != plan["baseline_revision"] or record["parent"] is not None
            or record["conditions"] != plan["evaluation_settings"]["conditions"]
            or record["initial"] is not None or record["role"] != "baseline"):
        return "unverifiable_paired_baseline"
    first = service_io.read(service_io.safe_path(directory, "execution/a1.json"))
    job = {**record, "kind": "baseline_launch"}
    failed = record["execution"].get("failed_launch")
    for launch in ("a1", "a2"):
        child = service_io.safe_path(root, job["path"])
        run = first if launch == "a1" else service_io.read(service_io.safe_path(
            child, "execution/execution.json",
        ))
        cleaned, valid = service_reference_result(root, child, plan, job, run, operator=operator)
        if failed == launch:
            raw = {**job, "execution": run, "assessment": run["assessment"]}
            if (run["assessment"]["verdict"] == "PASS"
                    or evaluation_reason(root, plan, raw, operator=operator)):
                return "unverifiable_paired_baseline"
            if launch == "a2" and any(step["id"] == "service" and step.get("pid")
                                      for step in run["steps"]):
                _paired_baseline.verify_pair(first, run)
            expected = _paired_baseline.failed(first, run, launch, cleaned)
            break
        if not valid or run["assessment"]["verdict"] != "PASS":
            return "unverifiable_paired_baseline"
        if launch == "a1":
            job = _paired_baseline.confirmation(job, service_choice(job, first))
    else:
        expected = _paired_baseline.result(plan, first, run)
        summary = service_io.read(service_io.safe_path(directory, "baseline.json"))
        if not service_io.same_json(expected["baseline"], summary):
            return "unverifiable_paired_baseline"
    if (not service_io.same_json(record["execution"], expected)
            or not service_io.same_json(service_io.read(service_io.safe_path(
                directory, "execution/execution.json",
            )), expected)
            or not service_io.same_json(record["assessment"], expected["assessment"])):
        return "unverifiable_paired_baseline"
    return None


def evaluation_reason(root, plan, record, *, operator=None):
    """Recheck the required receipts and gates for a reference, candidate or final run."""
    execution, assessed = record["execution"], record["assessment"]
    try:
        directory = service_io.safe_path(root, record["path"])
        if record.get("kind") == "baseline" and plan.get("baseline_rule") and (
            "baseline" in execution or "failed_launch" in execution or assessed["verdict"] == "PASS"
        ):
            return _paired_reason(root, directory, plan, record, operator)
        if "baseline" in execution:
            return "unverifiable_paired_baseline"
        guard = plan.get("comparison", {}).get("reference_guard")
        if execution.get("reference_guard_precheck") or (
            record["role"] == "candidate" and guard and not guard.get("disabled")
        ):
            ledger = record.get("reference_guard_before")
            reason = reference_guard.evaluate_reference_guard_precheck(
                guard, ledger, now=record["started_at"],
            )
            recorded_reason = execution.get("reference_guard_precheck")
            if reason or recorded_reason:
                if (record["role"] == "candidate" and reason == recorded_reason
                        and _guard_rejected(directory, execution, assessed, reason)):
                    return None
                return "unverifiable_reference_guard"
            if guard and not guard.get("disabled") and (
                ledger["epoch"] != record["reference_epoch"]
                or ledger.get("short_check_anchor") != record["initial"].get("short_check_anchor")
            ):
                return "unverifiable_reference_guard"
        expected = execution["binding"]
        if (
            any(not service_io.same_json(expected[key], record[key])
                for key in ("attempt_id", "revision", "conditions"))
            or ("stage_id" in record and any(expected.get(k) != record.get(k) for k in
                ("stage_id", "stage_protocol", "protocol_id", "reference_epoch")))
            or not expected["service_id"]
            or not expected["run_id"]
            or not service_io.same_json(service_io.read(directory / "request.json"), expected)
        ):
            return "unverifiable_selected_attempt_binding"
        config = record["conditions"]["effective_config"]
        try:
            actual_config = service_io.read(directory / "effective-config.json")
        except (ValueError, OSError):
            return "unverifiable_selected_configuration"
        if (not service_io.same_json(expected["effective_config"], config)
                or not service_io.same_json(actual_config, config)):
            return "unverifiable_selected_configuration"

        cold = plan["evaluation_settings"].get("verify_cold_operator") is True
        if cold:
            frozen = plan["evaluation_settings"]["conditions"]["effective_config"]
            if operator is None or config != frozen:
                return "unverifiable_evaluation_evidence"
            operator.verify_protocol(plan["evaluation_settings"])
            protocol = service_io.safe_path(root, record["protocol_path"])

        def receipt(stage):
            path = service_io.safe_path(directory, "execution/" + stage + "/result.json")
            doc = service_io.read(path)
            if not service_io.same_json(doc.get("binding"), expected):
                raise ValueError("Incompatible stage binding")
            if cold:
                operator.verify_stage(directory, execution, stage, doc)
            return doc

        if service.refresh_final_baseline(plan) and record["role"] == "final":
            job = final_baseline_job(plan, record)
            child = service_io.safe_path(root, job["path"])
            run = service_io.read(service_io.safe_path(child, "execution/execution.json"))
            _, valid = service_reference_result(root, child, plan, job, run, operator=operator)
            if not valid or execution.get("final_baseline") != service_choice(job, run):
                return "unverifiable_final_baseline"
        elif plan.get("baseline_rule") and "final_baseline" in execution:
            return "unverifiable_final_baseline"

        precheck_path = service_io.safe_path(directory, "execution/precheck/result.json")
        precheck = service_io.read(precheck_path)
        settings = plan["evaluation_settings"]
        continuation = coverage_dispatch(settings, precheck, expected)
        if coverage_enabled(settings):
            path = service_io.safe_path(directory, "coverage-dispatch.json")
            if (service_io.read(path) if path.exists() else None) != continuation:
                return "unverifiable_evaluation_evidence"
            step = verify_coverage_process(root, directory, plan, record, execution)
            if step["result"] != precheck:
                return "unverifiable_evaluation_evidence"
            if assessed["reason"] == "functional_check_rejected" and any(
                s is not step and s["status"] != "skipped" for s in execution["steps"]
            ):
                return "unverifiable_evaluation_evidence"
        if assessed["reason"] == "functional_check_rejected":
            if cold:
                operator.verify_precheck(directory, execution, precheck, protocol)
            status = precheck.get("status")
            rejected = status == "candidate_failure" or (
                status == "completed" and precheck.get("passed") is False
            )
            retained = next(
                (step.get("result") for step in execution["steps"] if step["id"] == "precheck"),
                None,
            )
            if not rejected or retained != precheck or assessed["verdict"] != "FAIL":
                return "unverifiable_evaluation_evidence"
            return None
        allowed = continuation is not None or (
            precheck.get("passed") is True and precheck.get("status") == "completed"
        )
        if check := service_short_check(plan, record):
            reason, probe = service_short_check_receipt(root, directory, check, record, execution)
            if probe != execution.get("short_check") or not allowed:
                return "unverifiable_reference_guard"
            if reason:
                return (None if _guard_rejected(directory, execution, assessed, reason)
                        else "unverifiable_reference_guard")
        if assessed["reason"] in reference_guard.REFERENCE_BLOCK_REASONS:
            return "unverifiable_reference_guard"
        ready = receipt("ready")
        if continuation:
            launch, = (s for s in execution["steps"] if s["id"] == "service")
            if launch["status"] != "completed" or launch["pid"] != ready["owner_pid"]:
                return "unverifiable_evaluation_evidence"
        if not allowed or ready.get("status") != "completed":
            return "unverifiable_evaluation_evidence"
        owner = None
        if execution.get("evaluation_path") == "box":
            if cold or record.get("kind") == "baseline_launch":
                return "unverifiable_evaluation_evidence"
            matches = True
            if not _box_ready(root, plan, record, execution, ready, receipt):
                return "unverifiable_box_activation"
        else:
            if execution.get("box", {}).get("cold_loaded"):
                launch = next(step for step in execution["steps"] if step["id"] == "service")
                owner = service_io.read(service_io.safe_path(root, launch["owner_path"]))
                if not plan.get("box_round") or record["kind"] != "round" or (
                    launch["pid"] != owner["pid"]
                ):
                    return "unverifiable_evaluation_evidence"
            else:
                owner = service_io.read(service_io.safe_path(directory, "service/owner.json"))
            matches = cold_operator_matches(settings, ready)
            if cold:
                evidence = operator.verify_precheck(directory, execution, precheck, protocol)
                operator.verify_service(
                    directory, execution, ready, evidence, receipt("stop"), owner,
                )
            if record.get("kind") == "baseline_launch":
                values = command_values(root, directory, plan, directory / "workspace",
                                        directory / "service.json")
                values["protocol"] = str(service_io.safe_path(root, record["protocol_path"]))
                commands = {
                    name: expand_command(settings["commands"][name], values)
                    for name in ("precheck", "service", "ready", "warmup",
                                 "measure", "quality", "stop")
                }
                commands["service"] = [*plan["evaluation_prefix"], *commands["service"]]
                _paired_baseline.verify_launch(
                    directory, record, owner, commands, settings, values["protocol"],
                    operator_matches=matches,
                )
            if (
                not service.service_ready(ready, revision=expected["revision"], pid=owner["pid"],
                                          expected=matches)
                or ready.get("loaded_root") != owner["cwd"]
                or any(owner.get(k) != v for k, v in expected.items())
            ):
                return "unverifiable_evaluation_evidence"
        role = record["role"]
        sampling = settings["sampling"][role]
        if not matches:
            steps = {s["id"]: s for s in execution["steps"]}
            if (assessed["reason"] != "cold_operator_mismatch" or assessed["verdict"] != "FAIL"
                    or execution["measurements"] is not None
                    or any(s["status"] != "skipped" for s in steps.values()
                           if s["id"].startswith(("warmup", "measure", "quality", "profile")))):
                return "unverifiable_evaluation_evidence"
            return None
        if assessed["reason"] == "cold_operator_mismatch":
            return "unverifiable_evaluation_evidence"
        policy = s4.sampling_policy(plan, role, record.get("stage_id"))
        if cold:
            if policy:
                count = sum(s["id"].startswith("measure-") for s in execution["steps"])
                sampling = {**sampling, "repetitions": count}
            failed = assessed["reason"] == "cold_operator_incorrect"
            operator.verify_probes(directory, config, execution, receipt, sampling, failed=failed)
            if failed:
                return None if assessed["verdict"] == "FAIL" else "unverifiable_evaluation_evidence"
        for i in range(sampling["warmups"]):
            if receipt(f"warmup-{i + 1:03d}").get("status") != "completed":
                return "unverifiable_evaluation_evidence"
        mode = s4.mode(settings, plan.get("candidate_pre_check"))
        if execution.get("s4_mode") != mode and not (
            mode == "task" and "s4_mode" not in execution and "baseline_rule" not in plan
        ):
            return "unverifiable_evaluation_evidence"
        private_s4 = s4.request_level(settings["sampling"])
        calibrating = role == "baseline" and not record.get("initial")
        if plan.get("baseline_rule") and execution.get("s4_calibration", False) != calibrating:
            return "unverifiable_evaluation_evidence"
        if plan.get("baseline_rule"):
            s4.check_windows(directory, execution, sampling)
        if mode == "matrix" or plan.get("baseline_rule"):
            docs = s4.replay_measurements(root, directory, settings, record, receipt, policy=policy)
            if docs is None:
                if _stop_verified(root, execution, record, receipt, owner, ready):
                    return None
                return "unverifiable_evaluation_evidence"
        elif mixed_task.adaptive(settings["sampling"]):
            docs = mixed_task.replay(directory, execution, receipt)
        else:
            docs = [receipt(f"measure-{i + 1:03d}") for i in range(sampling["repetitions"])]
        if "s4_stop" in execution or assessed["reason"] == "s4_early_stop":
            return "unverifiable_evaluation_evidence"
        if any(doc.get("status") != "completed" for doc in docs):
            return "unverifiable_evaluation_evidence"
        review = None
        if "mixed_review" in settings["sampling"]:
            protocol = service_io.safe_path(root, record.get("protocol_path", "frozen/protocol"))
            review = mixed_task.evaluate(settings, protocol, directory, docs)
            if execution.get("mixed_review") != review:
                return "unverifiable_evaluation_evidence"
        task = None
        if "request_profile" in settings["sampling"]:
            task = _s4_review.TaskWindow(
                root, directory, settings["sampling"]["request_profile"],
                execution.get("final_baseline") or record.get("initial"), replay=True,
                load=_s4_isolated.options(settings),
            )
            for doc in docs:
                task.append(doc)
        try:
            measured = service.aggregate_service_measurements(
                settings, docs, role, matrix_policy=policy,
                baseline_launch=record.get("kind") == "baseline_launch",
            )
        except median_ci.Unconverged as error:
            if not policy:
                raise
            diagnostics = _s4_review.probability_review(task, settings)
            if not service_io.same_json(execution.get("s4_review"), diagnostics):
                return "unverifiable_evaluation_evidence"
            assessment, quality = s4.exhausted(settings, expected, docs, policy, review=diagnostics)
            step, = (s for s in execution["steps"] if s["id"] == "quality")
            if (execution.get("failed_stage") != "median_ci"
                    or not service_io.same_json(execution["median_ci"], error.result)
                    or not service_io.same_json(assessed, assessment)
                    or execution["assessment"] != assessed or execution["measurements"] is not None
                    or record.get("selected")
                    or not _stop_verified(root, execution, record, receipt, owner, ready)):
                return "unverifiable_evaluation_evidence"
            if quality:
                score = service.service_quality_score(settings, quality)
                if (step["status"] != "completed"
                        or not service_io.same_json(step["result"], quality)
                        or not service_io.same_json(receipt("quality"), quality)
                        or not service_io.same_json(execution["quality_score"], score)):
                    return "unverifiable_evaluation_evidence"
            elif step["status"] != "skipped" or execution["quality_score"] is not None:
                return "unverifiable_evaluation_evidence"
            return None
        if policy and ("median_ci" in execution or execution.get("failed_stage") == "median_ci"):
            return "unverifiable_evaluation_evidence"
        if private_s4 and plan.get("baseline_rule"):
            s4_review = _s4_review.evaluate(
                root, directory, settings, record, docs, measured,
                execution.get("final_baseline"), task,
                baseline_rule=plan["baseline_rule"], replay=True,
            )
            if not service_io.same_json(execution["s4_review"], s4_review):
                return "unverifiable_evaluation_evidence"
        if ("isolated_mixed" in settings["sampling"] and record["kind"] == "round"
                and service.service_profile_eligible(assessed["reason"])):
            decision = _s4_diagnostic.diagnostic_plan(root, settings, record, assessed, measured)
            if not service_io.same_json(execution.get("profile_decision"), decision):
                return "unverifiable_evaluation_evidence"
            if not decision["kinds"] and ("capture" in execution or execution.get("profile")):
                return "unverifiable_evaluation_evidence"
            _s4_diagnostic.verify(directory, settings, execution)
        if measured != execution["measurements"]:
            return "unverifiable_evaluation_evidence"
        gate = service.service_trial_gate(
            plan, record, measured, final_baseline=execution.get("final_baseline")
        )
        if gate != assessed["performance"]:
            return "unverifiable_evaluation_evidence"
        if gate.get("inconclusive"):
            decision = service.service_measurement_decision(
                role, record.get("reference_kind"), gate, settings["quality"]
            )
            if assessed != decision.assessment or execution["quality_score"] is not None:
                return "unverifiable_evaluation_evidence"
            return None
        # Legacy condition refreshes and the independent final baseline collect performance only.
        if record.get("reference_kind") in ("parent", "final_baseline"):
            if assessed["verdict"] != "PASS" or execution["quality_score"] is not None:
                return "unverifiable_evaluation_evidence"
            return None
        passed = gate["passed"]
        if passed or "stage_id" in record or (private_s4 and _s4_matrix.builtin(settings)):
            reference_path = service.quality_reference(
                role, record.get("reference_kind"), settings["quality"],
            )
            if reference_path:
                protocol = service_io.safe_path(root, record["protocol_path"])
                quality = service_io.read(service_io.safe_path(protocol, reference_path))
                if plan.get("baseline_rule"):
                    service.check_service_quality_reference(
                        settings, quality, record["revision"], record["conditions"],
                    )
                retained = next((s for s in execution["steps"] if s["id"] == "quality"), {})
                if quality != retained.get("result") or retained.get("path") != reference_path:
                    return "unverifiable_evaluation_evidence"
            else:
                quality = receipt("quality")
                if cold:
                    operator.verify_quality(directory, config, quality)
            if private_s4 and _s4_matrix.builtin(settings) and (
                quality != s4.quality_result(
                    settings, expected, docs, review=execution.get("s4_review"),
                )
            ):
                return "unverifiable_evaluation_evidence"
            if quality.get("status") == "candidate_failure":
                score, passed = None, False
            elif reference_path or quality.get("status") == "completed":
                score = service.service_quality_score(settings, quality)
                reference = record.get("initial") or record.get("parent")
                passed = service.service_quality_passed(
                    settings, score, reference["quality_score"] if reference else score,
                    mixed_review=review,
                )
            else:
                return "unverifiable_evaluation_evidence"
            if score != execution["quality_score"] or passed != assessed["quality_passed"]:
                return "unverifiable_evaluation_evidence"
            if plan.get("baseline_rule") and private_s4 and _s4_matrix.builtin(settings):
                decision = service.service_quality_decision(
                    role, gate, passed, kl=s4_review.get("kl"),
                )
                if (not service_io.same_json(assessed, decision.assessment)
                        or assessed["verdict"] == "INCONCLUSIVE" and record.get("selected")):
                    return "unverifiable_evaluation_evidence"
                return None
        if assessed["verdict"] != ("PASS" if passed and gate["passed"] else "FAIL"):
            return "unverifiable_evaluation_evidence"
    except (OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration):
        return "unverifiable_evaluation_evidence"
    return None


def _reference_records(state):
    for attempt in state["attempts"]:
        if (
            attempt["reference_epoch"] != state["reference_epoch"]
            or attempt["assessment"]["verdict"] != "PASS"
        ):
            continue
        if attempt["kind"] in ("baseline", "round"):
            yield attempt
        if attempt["kind"] == "refresh":
            # A refresh stores both jobs in a single observation. Identical references share a run.
            execution = attempt["execution"]
            for i, (ref, run) in enumerate(zip(execution["references"], execution["runs"])):
                yield {
                    **ref,
                    "candidate_kind": ref["kind"],
                    "kind": "refresh",
                    "role": "baseline",
                    "path": Path(ref["path"]).parent.as_posix(),
                    "reference_kind": (
                        "stage_parent" if "refresh_initial" not in attempt else
                        ("stage_baseline", "stage_parent")[i] if attempt.get("switch_target") else
                        ("initial", "parent")[i]
                    ),
                    "parent": None,
                    "initial": (execution["references"][0] if i and (
                        attempt.get("switch_target") or "s4_groups" in ref["measurements"]
                        or "s4_review" in run
                    ) else None),
                    "assessment": run["assessment"],
                    "execution": run,
                }


def service_round_choice(plan, record, incumbent):
    """Use the same frozen ranking for live selection and historical replay."""
    if record["assessment"]["verdict"] != "PASS":
        return None, False
    choice = service_choice(record, record["execution"])
    return choice, incumbent is None or service.prefer_service_measurements(
        plan["evaluation_settings"], choice["measurements"]["values"],
        incumbent["measurements"]["values"],
    )


def _incomplete_screening(root, plan, record, task_checks=None):
    if record["kind"] != "round" or plan.get("candidate_pre_check") != _screening_evidence.LEVEL:
        return False
    check = record.get("pre_check") or {}
    return (check.get("candidate_pre_check") != _screening_evidence.LEVEL
            or check.get("verdict") not in ("PASS", "INCONCLUSIVE", "timeout")
            or _screening_evidence.service_incomplete(root, record, task_checks))


def service_references_reason(root, plan, state, *references, operator=None):
    """Check the accepted reference chain once per run, including its original measurements."""
    records = {r["attempt_id"]: r for r in _reference_records(state)}
    remaining = [ref for ref in references if ref is not None]
    verified = set()
    while remaining:
        ref = remaining.pop()
        if not isinstance(ref, dict) or not isinstance(ref.get("attempt_id"), str):
            return "unverifiable_selected_attempt_binding"
        record = records.get(ref["attempt_id"])
        if record is None:
            return "unverifiable_selected_attempt_binding"
        if (record["kind"] == "round"
                and plan.get("candidate_pre_check") == _screening_evidence.LEVEL
                and record.get("selected") is not True):
            return "unverifiable_selected_attempt_binding"
        expected = service_choice(record, record["execution"])
        for key, value in expected.items():
            if key != "parent_reference_at_acceptance" and ref.get(key) != value:
                return "unverifiable_selected_attempt_binding"
        # The parent snapshot used by final omits its own ancestry.
        if "parent_reference_at_acceptance" in ref:
            parent = ref["parent_reference_at_acceptance"]
            expected_parent = record["parent"]
            if parent is not None and not isinstance(parent, dict):
                return "unverifiable_selected_attempt_binding"
            if (parent or {}).get("attempt_id") != (expected_parent or {}).get("attempt_id"):
                return "unverifiable_selected_attempt_binding"
            if parent is not None:
                remaining.append(parent)
        if "stage_id" in state and any(
            ref.get(k) != state[k] for k in ("stage_id", "stage_protocol", "protocol_id")
        ):
            return "unverifiable_selected_attempt_binding"
        if ref["conditions"] != state["conditions"]:
            return "incompatible_selected_conditions"
        if ref["attempt_id"] in verified:
            continue
        reason = evaluation_reason(root, plan, record, operator=operator)
        if reason:
            return reason
        if _incomplete_screening(root, plan, record):
            return "unverifiable_selected_screening"
        verified.add(ref["attempt_id"])
        remaining.extend(r for r in (record["initial"], record["parent"]) if r is not None)
    return None


def unsettled_s4_window(plan, record):
    if "s4_policy" not in plan or (not plan.get("baseline_rule")
                                   and "s4" not in plan["evaluation_settings"]["sampling"]):
        return False
    execution = record["execution"]
    if plan.get("baseline_rule") and record["assessment"]["reason"] == "s4_kl_unresolved":
        return True
    return (record["assessment"]["reason"] == "median_ci" or "median_ci" in execution
            or execution.get("failed_stage") == "median_ci")


def service_final_source(root, plan, state, attempt_id, target, *, operator=None):
    """Recheck a retained acceptance without making it the session's local parent."""
    source = next((row for row in state["attempts"] if row["attempt_id"] == attempt_id), None)
    if (not source or source["kind"] != "round" or source["role"] != "candidate"
            or attempt_id not in state["accepted_attempt_ids"]
            or source["assessment"]["verdict"] != "PASS"
            or source["reference_epoch"] != state["reference_epoch"]
            or source["conditions"] != state["conditions"]
            or source["protocol_path"] != state["protocol_path"]
            or any(source[key] != target[key] for key in (
                "revision", "candidate_id", "protocol_path", "reference_epoch"))
            or service_settlement_reason(root, plan, state, source, operator=operator)):
        return None
    return service_choice(source, source["execution"])


def service_settlement_reason(root, plan, state, record, *, operator=None, task_checks=None):
    """Recheck the evidence needed to settle this attempt's verdict."""
    kind = record["kind"]
    assessed = record["assessment"]
    if kind == "baseline" and plan.get("baseline_rule") and (
        "baseline" in record["execution"] or "failed_launch" in record["execution"]
        or assessed["reason"] == "quality_gate_not_met"
    ):
        return evaluation_reason(root, plan, record, operator=operator)
    if (kind in ("baseline", "round", "final") and assessed["verdict"] == "INCONCLUSIVE"
            and unsettled_s4_window(plan, record)):
        return evaluation_reason(root, plan, record, operator=operator)
    coverage_rejection = (kind in ("baseline", "round")
                          and assessed["reason"] == "functional_check_rejected"
                          and coverage_enabled(plan.get("evaluation_settings", {})))
    if (coverage_rejection or kind in ("baseline", "round")
            and assessed["reason"] in reference_guard.REFERENCE_BLOCK_REASONS):
        return evaluation_reason(root, plan, record, operator=operator)
    if kind not in ("baseline", "round", "final") or (
        assessed["verdict"] not in ("PASS", "FAIL")
        and assessed["reason"] not in service.INCOMPARABLE_REASONS
    ):
        return None
    if (kind == "round" and assessed["verdict"] == "FAIL"
            and (record.get("static_check", {}).get("status") == "rejected"
                 or record.get("pre_check", {}).get("verdict") == "FAIL")
            and record["execution"].get("status") == "not_started"):
        return None
    if assessed["reason"] == "functional_check_rejected" and kind != "final":
        if plan["evaluation_settings"].get("verify_cold_operator") is True:
            return evaluation_reason(root, plan, record, operator=operator)
        return None
    reason = evaluation_reason(root, plan, record, operator=operator)
    if reason:
        return reason
    if kind == "baseline":
        return None
    selected = state["best"] if kind == "final" else None
    if kind == "final" and "source_attempt_id" in record:
        source = service_final_source(
            root, plan, state, record["source_attempt_id"], record, operator=operator,
        )
        if (not source or source["parent_reference_at_acceptance"] != record["parent"]
                or source != record.get("selected_at_final")):
            return "unverifiable_selected_attempt_binding"
        selected = None
    reason = service_references_reason(
        root, plan, state, record["parent"], record["initial"], selected, operator=operator,
    )
    if not reason and _incomplete_screening(root, plan, record, task_checks):
        return "incomplete_screening"
    return reason
