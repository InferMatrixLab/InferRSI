"""Task-private, advisory CPU predictions and dispatch of bounded Ascend measurements."""

import json
import time
from statistics import median

from ...records import service_io as io
from ...records.atomic_json import durable_write_json


def validate(settings):
    """Check prepared evidence against the service deployment before any device use."""
    policy = settings["mindie_screening"]
    conditions = settings["conditions"]
    config = conditions["effective_config"]
    try:
        identity = policy["identity"]
        if (identity["conditions"] != conditions or not identity["version"]
                or identity["protocol_id"] != settings["protocol_id"]
                or not isinstance(identity["model"], str)
                or not identity["sku"].startswith("Ascend")
                or type(identity["tp"]) is not int or identity["tp"] < 1
                or type(policy["reuse"]) is not int or policy["reuse"] < 1
                or not io.finite_number(policy["noise"]) or policy["noise"] < 0
                or not io.finite_number(policy["preparation_seconds"])
                or policy["preparation_seconds"] < 0
                or not isinstance(policy["history"], dict)
                or any(mode not in ("cold", "warm") or not isinstance(samples, list)
                       or not all(map(io.positive_number, samples))
                       for mode, samples in policy["history"].items())
                or type(policy.get("short_measurement", False)) is not bool
                or not isinstance(policy["table"], list) or not policy["table"]
                or not all(io.positive_number(row["ms"])
                           and row["phase"] in ("decode", "prefill") and row["lengths"]
                           and all(type(n) is int and n > 0 for n in row["lengths"])
                           and type(row["prefix"]) is int and row["prefix"] >= 0
                           for row in policy["table"])):
            raise ValueError("Invalid MindIE deployment or cost table")
        if policy.get("short_measurement"):
            hotspot = policy["hotspot"]
            if (settings["protocol_id"] != "ascend-hotspot-cold-v2"
                    or not settings.get("verify_cold_operator") or identity["tp"] != 1
                    or settings["cold_device_lease"] != config["lease"]
                    or hotspot["sku"] != identity["sku"] or not hotspot["occurrence"]
                    or hotspot["trace"] != config["trace"]
                    or hotspot["operator"] != config["operator"]
                    or not io.positive_number(hotspot["observed_us"])
                    or not io.positive_number(hotspot["predicted_us"])):
                raise ValueError("Incompatible MindIE short measurement")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Incomplete MindIE screening settings") from exc


def _compatible(conditions, identity):
    config = conditions["effective_config"]
    profile = config.get("hardware_profile", {})
    parallel = profile.get("parallelism", {})
    runtime = conditions["runtime"].lower()
    model = profile.get("model", conditions["model"]).rsplit("/", 1)[-1]
    return (any(tag in runtime for tag in ("cann", "ascend", "npu", "mindie"))
            and identity["model"].casefold() == model.casefold()
            and config.get("soc", identity["sku"]) == identity["sku"]
            and parallel.get("tp", 1) == identity["tp"]
            and parallel.get("dp", 1) == parallel.get("pp", 1) == 1
            and not parallel.get("expert_parallel"))


def _path(root, attempt, name):
    return io.safe_path(root, f".private/mindie/{attempt['attempt_id']}/{name}.json")


def _write(root, attempt, name, data):
    path = _path(root, attempt, name)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    durable_write_json(path, {"attempt_id": attempt["attempt_id"], **data}, exclusive=True)


def defer_to_box(root, plan):
    """Wait for the existing Box admission to resolve reuse or a cold fallback."""
    if not plan.get("box_round"):
        return False
    from .box_resident import read_owner_record

    return read_owner_record(root) is not None


def startup(root, box):
    if box:
        from .box_resident import session_zygote_cleanup_pending

        if (session_zygote_cleanup_pending(root)
                and not session_zygote_cleanup_pending(root, allow_active=True)):
            return "warm"
    return "cold"


def record_full_run(root, pending, mode, seconds, steady):
    """Only complete formal runs can contribute a future timing reference."""
    _write(root, pending, "reference", {"startup": mode, "seconds": seconds, "steady": steady})


def _budget(root, pending, policy, mode):
    history = policy["history"]
    samples = list(history.get(mode, []))
    steady = []
    for reference in (pending.get("parent"), pending.get("initial")):
        if not reference or reference["conditions"] != pending["conditions"]:
            continue
        path = _path(root, reference, "reference")
        if path.is_file():
            observed = io.read(path)
            if observed["attempt_id"] != reference["attempt_id"]:
                raise ValueError("Mismatched reference")
            if observed["startup"] == mode:
                samples.append(observed["seconds"])
            steady.append(observed["steady"])
        if reference == pending.get("initial"):
            break
    costs = samples or steady
    if not costs or not all(map(io.positive_number, costs)):
        return 0.0
    share = policy["preparation_seconds"] / policy["reuse"]
    return max(0.0, median(costs) / 10 - share)


def _window_ms(window, table, batches):
    """Advance a single virtual device through one equal-work request window."""
    remaining = dict(enumerate(window["requests"]))
    if any(type(r["length"]) is not int or r["length"] < 1
           or not io.finite_number(r.get("arrival_ms", 0)) or r.get("arrival_ms", 0) < 0
           for r in remaining.values()):
        raise ValueError("Invalid request window")
    now = 0.0
    for batch in batches:
        if not isinstance(batch, list) or not batch or not all(
                type(i) is int and i in remaining for i in batch):
            raise ValueError("Invalid batch")
        rows = [remaining.pop(i) for i in batch]
        lengths = [r["length"] for r in rows]
        start = max(now, max(r.get("arrival_ms", 0) for r in rows))
        cost = next((row["ms"] for row in table if row["phase"] == window["phase"]
                     and row["prefix"] == window.get("prefix", 0)
                     and row["lengths"] == lengths), None)
        if cost is None:
            return None
        now = start + cost
    if remaining or not io.positive_number(now):
        raise ValueError("Incomplete window")
    return now


def _prediction(root, plan, pending, policy, buckets, deadline):
    table = policy["table"]
    result = {"status": "completed", "advice": "unknown", "buckets": buckets}
    if "R1_kernel" in buckets and policy.get("hotspot"):
        result.update(step=table[0], hotspot=policy["hotspot"],
                      reason="kernel_implementation_unmodeled")
    elif "R2_scheduler" in buckets and (window := policy.get("window")):
        from .. import artifact_sandbox

        directory = io.safe_path(root, pending["path"])
        candidate = io.safe_path(directory, plan["candidate_name"])
        source = artifact_sandbox.read_regular(io.safe_path(candidate, window["entry"]), 65536)
        try:
            batches, = artifact_sandbox.replay(
                source, [[window["requests"], table]], deadline=deadline,
            )
        except artifact_sandbox.SandboxUnavailable:
            return dict(result, status="inconclusive", reason="cpu_isolation_unavailable")
        if not isinstance(batches, list):
            return dict(result, status="inconclusive", reason="missing_decisions")
        current = _window_ms(window, table, batches)
        parent = pending["parent"]
        if parent["kind"] == "baseline":
            baseline = _window_ms(window, table, window["parent_batches"])
        else:
            previous = _path(root, parent, "s1")
            baseline = io.read(previous)["s1"].get("window_ms") if previous.is_file() else None
        if current is None or not io.positive_number(baseline):
            return dict(result, reason="uncovered_window", window_ms=current)
        delta = current / baseline - 1
        result.update(window_ms=current, parent_ms=baseline, relative_change=delta,
                      advice=_advice(delta, policy["noise"]))
    else:
        result.update(step=table[0], reason="no_comparable_change")
    return result


def _advice(change, noise):
    if abs(change) <= noise:
        return "unknown"
    return "regression" if change > 0 else "improvement"


def begin(root, plan, pending, buckets, *, box=False, hot=False):
    """Reuse an existing observation when recovering the same attempt."""
    start = time.monotonic()
    path = _path(root, pending, "s1")
    if path.exists():
        return
    if hot:
        _write(root, pending, "s1", {"startup": "hot", "s1": _skip("hot_switch")})
        _write(root, pending, "s3", _skip("hot_switch"))
        return
    settings = plan["evaluation_settings"]
    policy = settings["mindie_screening"]
    mode = startup(root, box)
    parent = pending["parent"]
    budget = 0.0
    try:
        conditions = pending["conditions"]
        if (conditions != settings["conditions"] or conditions != parent["conditions"]
                or policy["identity"]["conditions"] != conditions
                or not _compatible(conditions, policy["identity"])):
            result = _skip("deployment_changed")
        else:
            budget = _budget(root, pending, policy, mode)
            deadline = min(start + budget, start + pending["evaluation_deadline"] - time.time())
            if time.monotonic() >= deadline:
                result = _skip("insufficient_budget")
            else:
                result = _prediction(root, plan, pending, policy, buckets, deadline)
                if time.monotonic() >= deadline:
                    result = {"status": "inconclusive", "reason": "timeout", "advice": "unknown"}
    except (KeyError, ValueError, TypeError, OSError, ArithmeticError, IndexError, AttributeError):
        result = {"status": "inconclusive", "reason": "unavailable_input", "advice": "unknown"}
    _write(root, pending, "s1", {
        "startup": mode, "snapshot_id": pending["pre_check"]["snapshot_id"],
        "stage_id": pending.get("stage_id"), "protocol_id": settings["protocol_id"],
        "parent_id": parent["attempt_id"], "budget_seconds": budget,
        "preparation_seconds": policy["preparation_seconds"],
        "charge_seconds": policy["preparation_seconds"] / policy["reuse"],
        "elapsed_seconds": time.monotonic() - start, "s1": result,
    })


def _skip(reason):
    return {"status": "skipped", "reason": reason}


def finish_precheck(root, pending):
    if not _path(root, pending, "s3").exists():
        _write(root, pending, "s3", _skip("device_precheck_incomplete"))


def short_measurement(root, plan, pending, *, leased, deadline):
    """Only the verified cold precheck can consume the approved additional device time."""
    started = time.monotonic()
    settings = plan["evaluation_settings"]
    policy = settings["mindie_screening"]
    parent = pending["parent"]
    path = _path(root, pending, "s1")
    if not path.exists():
        from ...evaluator import _l1_timing

        admission = _l1_timing.read_evidence(root, pending["attempt_id"], "admission",
                                             optional=True)
        if admission is None:
            _write(root, pending, "s1", {"s1": _skip("no_screening_scope")})
        else:
            begin(root, plan, pending, admission["l1_plan"]["matched_buckets"],
                  box=bool(plan.get("box_round")))
    if _path(root, pending, "s3").exists():
        return ""
    info = io.read(path)
    s1 = info["s1"]
    reason = "no_eligible_hotspot"
    if s1["status"] != "completed":
        reason = s1["reason"]
    elif not policy.get("short_measurement"):
        reason = "short_measurement_not_authorized"
    elif not leased and policy.get("hotspot"):
        reason = "no_device_lease"
    elif (leased and settings["protocol_id"] == "ascend-hotspot-cold-v2"
          and settings.get("verify_cold_operator") is True and s1.get("hotspot")
          and s1["hotspot"] == policy["hotspot"]
          and info["attempt_id"] == pending["attempt_id"]
          and info["snapshot_id"] == pending["pre_check"]["snapshot_id"]
          and info["parent_id"] == parent["attempt_id"]):
        dispatch = time.monotonic() - started
        remaining = info["budget_seconds"] - info["elapsed_seconds"] - dispatch
        baseline = (parent.get("measurements") or {}).get("values", {}).get("compute")
        if not io.positive_number(baseline):
            reason = "missing_parent_time"
        elif min(remaining, deadline - time.monotonic()) <= 4 * baseline:
            reason = "insufficient_budget"
        else:
            return json.dumps({"attempt_id": pending["attempt_id"], "parent_s": baseline,
                               "parent_id": info["parent_id"], "snapshot_id": info["snapshot_id"],
                               "budget_s": remaining, "deadline": deadline, "dispatch_s": dispatch,
                               "output": str(_path(root, pending, "s3")),
                               "noise": policy["noise"], "hotspot": policy["hotspot"]})
    _write(root, pending, "s3", _skip(reason))
    return ""
