"""Bind a host controller to service sessions without importing its scheduling policy."""

import time
import uuid
from contextlib import ExitStack
from pathlib import Path

from ..evaluator import s4
from ..evaluator.service_evidence import service_reference_cleanup
from ..executor.device_lease import DeviceLease, LeaseError, resolve_box_lease_dir
from ..executor.serving._box_devices import service_lease_devices
from ..records import service_io
from ..records.atomic_json import durable_write_json


def _launch_identity(request):
    return {key: request[key] for key in ("attempt_id", "service_id", "run_id")}


def native_service_lease(plan, devices):
    """Resolve the session's native device namespace, if it owns one."""
    if device := plan["evaluation_settings"].get("cold_device_lease"):
        if list(devices) != [device]:
            raise LeaseError("Device group differs from cold device lease")
        return DeviceLease(resolve_box_lease_dir())
    if box := plan.get("box_round"):
        if not (directory := box.get("lease_dir")):
            raise LeaseError("Missing Box lease directory")
        return DeviceLease(resolve_box_lease_dir(Path(directory), require_env=False))
    return None


def _control_owner(directory, control, cold):
    owner = {"calibration": str(directory)}
    # Older pool and Box reservations recorded only their attempt directory.
    if "lease_dir" in control:
        owner.update(lease_dir=control["lease_dir"], devices=control["devices"])
    if cold:
        owner["launches"] = control["launches"]
    return owner


def _committed_control(directory, control):
    """Only committed launches could have started a precheck process."""
    path = service_io.safe_path(directory, "control.json")
    if not path.exists():
        if "schema_version" in control and control["launches"]:
            raise ValueError("Missing calibration launch record")
        return control
    recorded = service_io.read(path)
    if recorded == control:
        return control
    # Pending and the cold owner can each be on either side of this binding.
    launch = recorded.pop("binding", None)
    if launch not in ("a1", "a2") or not isinstance(recorded["launches"], dict):
        raise ValueError("Calibration launch record changed")
    child = directory if launch == "a1" else service_io.safe_path(directory, "a2")
    request = service_io.read(service_io.safe_path(child, "request.json"))
    launches = recorded["launches"].copy()
    identity = launches.pop(launch)
    previous = {**recorded, "launches": launches}
    if (control not in (previous, recorded) or identity != _launch_identity(request)
            or launches.keys() != (set() if launch == "a1" else {"a1"})):
        raise ValueError("Invalid calibration launch binding")
    return previous


def _control_cleanup(directory, launches):
    if not isinstance(launches, dict) or launches.keys() not in (set(), {"a1"}, {"a1", "a2"}):
        return False
    for launch in ("a1", "a2"):
        child = directory if launch == "a1" else service_io.safe_path(directory, "a2")
        if launch not in launches:
            if (service_io.safe_path(child, "service").exists()
                    or service_io.safe_path(child, "execution/precheck/execution.json").exists()):
                return False
            continue
        receipt = service_io.safe_path(child, "execution/execution.json")
        if launch == "a1" and receipt.with_name("a1.json").exists():
            receipt = receipt.with_name("a1.json")
        run = service_io.read(receipt)
        request = service_io.read(service_io.safe_path(child, "request.json"))
        attempt = directory.name.removeprefix("attempt-") + ("-a2" if launch == "a2" else "")
        if (request.get("attempt_id") != attempt or run.get("status") != "completed"
                or run.get("external_cleanup_verified") is not True
                or run.get("client_cleanup_verified", True) is not True
                or not service_io.same_json(request, run.get("binding"))
                or launches[launch] != _launch_identity(request)
                or not service_reference_cleanup(child, run)):
            return False
        service, = (step for step in run["steps"] if step["id"] == "service")
        stop, = (step for step in run["steps"] if step["id"] == "stop")
        owner = service_io.read(service_io.safe_path(child, "service/owner.json"))
        result = service_io.read(service_io.safe_path(child, "execution/stop/result.json"))
        if (service["status"] != "completed" or service["pid"] != owner["pid"]
                or result["status"] != "completed"):
            return False
        s4.verify_client(child, stop, result, child / "workspace")
    return True


def recover_service_control(root, lease):
    """Release an interrupted control only on its own completed launch records."""
    from ._state import _control, _locked, _retained_service_plan

    marker = service_io.safe_path(root, "calibration/pending.json")
    if not marker.exists():
        return
    with _locked(root):
        try:
            control = service_io.read(marker)
            directory = service_io.safe_path(root, control["path"])
            plan = _retained_service_plan(root, *_control(root))
            cold = plan["evaluation_settings"].get("cold_device_lease")
            devices = control["devices"]
            lease = native_service_lease(plan, devices) or lease
            lease_dir = str(lease.directory.resolve())
            if (not devices or not isinstance(devices, list)
                    or control.get("lease_dir", None if cold else lease_dir) != lease_dir):
                raise ValueError("Calibration lease changed")
            committed = _committed_control(directory, control)
            owner = _control_owner(directory, committed, cold)
            if cold and committed != control and not lease.protected_by(cold, owner):
                owner = _control_owner(directory, control, cold)
            with ExitStack() as locks:
                for device in sorted(devices):
                    if lease.protected_by(device, owner):
                        locks.enter_context(lease.recover(device, owner))
                    elif committed["launches"] and "lease_dir" not in control:
                        raise LeaseError("Cannot identify the original calibration lease")
                    else:
                        # Reservation not yet published, or this member already returned.
                        locks.enter_context(lease.acquire(device))
                if not _control_cleanup(directory, committed["launches"]):
                    raise ValueError("Missing calibration cleanup evidence")
        except (OSError, ValueError, TypeError, KeyError, LeaseError) as exc:
            raise LeaseError("Control cleanup unconfirmed") from exc
        marker.unlink()


def measure_service_control(root, devices, lease):
    """Replay the original paired baseline without allocating a candidate round."""
    from . import _service_stages as stages
    from ._service_search import cleanup_pending
    from ._state import _control, _locked, _service_deadline, _service_load

    with _locked(root):
        plan, state = _service_load(root, *_control(root))
        deadline = _service_deadline(state) - plan["final_reserve_seconds"]
        if (state["state"] != "active" or state["pending"] or state["rounds"]
                or state.get("service_controller") or cleanup_pending(root)
                or time.time() >= deadline):
            raise ValueError("Service calibration requires an idle session before search")
        initial = state["initial_reference"]
        if (not initial or initial["conditions"] != state["conditions"]
                or not plan.get("baseline_rule")):
            raise ValueError("Missing paired reference")
        attempt = uuid.uuid4().hex
        job = {
            "attempt_id": attempt, "path": f"calibration/attempt-{attempt}",
            "kind": "baseline", "role": "baseline", "candidate_id": "baseline",
            "protocol_path": state["protocol_path"], "conditions": state["conditions"],
            "reference_epoch": state["reference_epoch"], "revision": plan["baseline_revision"],
            "source_repo": plan["working_candidate"], "initial": None, "parent": None,
            "service_devices": list(devices), "started_at": time.time(),
            **stages.binding(state, plan),
        }
        directory = service_io.safe_path(root, job["path"])
        directory.parent.mkdir(exist_ok=True)
        cold = plan["evaluation_settings"].get("cold_device_lease")
        try:
            keys = service_lease_devices(root, plan, devices)
            lease = native_service_lease(plan, devices) or lease
        except (LeaseError, ValueError):
            return None
        control = {"schema_version": 1, "path": job["path"], "devices": list(keys),
                   "launches": {}, "lease_dir": str(lease.directory.resolve())}
        marker = directory.parent / "pending.json"
        held = None

        def before_launch(launch, child):
            if launch in control["launches"]:
                return
            try:
                request = service_io.read(child / "request.json")
                control["launches"] = {**control["launches"], launch: _launch_identity(request)}
                durable_write_json(directory / "control.json", {**control, "binding": launch})
                durable_write_json(marker, control)
                if held:
                    held.bind_launch(control["launches"])
                durable_write_json(directory / "control.json", control)
            except OSError as exc:
                # The command runner would turn an OSError into a precheck receipt.
                raise LeaseError("Cannot record calibration launch") from exc

        with ExitStack() as locks:
            durable_write_json(marker, control, exclusive=True)
            owner = _control_owner(directory, control, cold)
            try:
                if cold:
                    held = locks.enter_context(lease.acquire(cold))
                    held.protect(owner)
                else:
                    locks.enter_context(lease.reserve_many(keys, owner))
            except LeaseError:
                marker.unlink()
                return None
            directory.mkdir()
            execution = stages.paired_baseline(
                root, directory, plan, job, deadline, before_launch, held,
            )
            if execution.get("cleanup_verified") is not True:
                raise LeaseError("Control cleanup unconfirmed")
            if held:
                held.confirm_cleanup(_control_owner(directory, control, cold))
        marker.unlink()
        return {**job, "execution": execution}


def release_service_resources(root):
    """Retire idle owners, keeping the session history and controller binding."""
    from ._service_search import cleanup_pending, retire_idle_resident
    from ._state import _control, _locked, _service_cleanup_confirmed

    with _locked(root):
        _, state = _control(root)
        if state["pending"] or not retire_idle_resident(root) or cleanup_pending(root):
            return False
        return (not state["attempts"]
                or _service_cleanup_confirmed(root, state, state["attempts"][-1]))


def bind_service_sessions(sessions, search_id, journal):
    _update_sessions(sessions, search_id, journal, release=False)


def unbind_service_sessions(sessions, search_id, journal):
    """Release only unused sessions that still belong to this controller."""
    _update_sessions(sessions, search_id, journal, release=True)


def _update_sessions(sessions, search_id, journal, *, release):
    """Check the entire group under native locks before publishing any membership."""
    from ._state import _control, _locked, _require_writable_service

    journal = Path(journal).resolve(strict=not release)
    owner = {"search_id": search_id, "journal": str(journal)}
    with ExitStack() as locks:
        updates = {}
        for root in sorted(sessions):
            locks.enter_context(_locked(root))
            plan, state = _control(root)
            if not service_io.is_service_record(plan):
                raise ValueError("Expected a service session")
            _require_writable_service(plan)
            current = state.get("service_controller")
            if release and current != owner:
                continue
            if not release and current == owner:
                continue
            if ((current and not release) or state["pending"] or state["rounds"]
                    or any(r["kind"] in ("round", "final") for r in state["attempts"])):
                raise ValueError("search_already_started")
            if release:
                del state["service_controller"]
            else:
                state["service_controller"] = owner
            updates[root] = state
        if release and updates and journal.exists():
            record = service_io.read(journal)
            if record.get("search_id") != search_id or record.get("phase") != "abandoned":
                raise ValueError("controller_active")
        for root, state in updates.items():
            durable_write_json(root / "state.json", state)


def admission(root, state, request):
    """Match the live reservation under the session lock, even after a host restart."""
    if request.action not in ("round", "final"):
        return None
    owner = state.get("service_controller")
    if not owner and request.dispatch_id is None:
        return None
    if not owner or not request.dispatch_id:
        raise ValueError("Only the registered service controller can dispatch this request")
    record = service_io.read(Path(owner["journal"]))
    dispatch = record.get("dispatch") or {}
    if (record.get("search_id") != owner["search_id"]
            or dispatch.get("session") != str(root)
            or dispatch.get("action") != request.action
            or dispatch.get("dispatch_id") != request.dispatch_id
            or any(row.get("dispatch_id") == request.dispatch_id for row in state["attempts"])):
        raise ValueError("Unrecognized service controller dispatch")
    if request.action == "final":
        target = dispatch["target"]
        if (state["best"] or {}).get("attempt_id") != target["holder_attempt_id"]:
            raise ValueError("target_changed")
    return dispatch
