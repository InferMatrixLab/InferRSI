"""Run one fixed pair of service sessions through calibration, rounds and Final."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

from ...executor.device_lease import DeviceLease, LeaseError, resolve_box_lease_dir
from ...executor.serving.hardware import service_device_environment
from ...records.stream_pool.observation import root_id
from ...records.stream_pool.projection import fields
from .. import (
    measure_service_control,
    observe_service_records,
    recover_service_control,
    release_service_resources,
)
from .comparison import _overlap, device_group, paired_observation
from .final_evidence import Conflict, require
from .search import PairedSearch


def _control(row):
    return {**fields(row, "revision", "run_id", "started_at", "ended_at", "windows"),
            "values": row["measurements"]["values"]}


def _native_lease(plan, group):
    settings = plan["evaluation_settings"]
    service_device_environment(settings, group, error_cls=LeaseError)
    if device := settings.get("cold_device_lease"):
        if group != (device,):
            raise LeaseError("Device group differs from cold device lease")
        return DeviceLease(resolve_box_lease_dir())
    if box := plan.get("box_round"):
        return DeviceLease(resolve_box_lease_dir(Path(box["lease_dir"]), require_env=False))
    return None


def _measure(sessions, groups, lease, pair):
    def control(slot):
        root, group = sessions[slot], groups[slot]
        plan = observe_service_records(root)[0]
        try:
            native = _native_lease(plan, group)
            if native and not plan.get("box_round"):
                with native.acquire(group[0]):
                    pass
        except LeaseError as exc:
            raise Conflict("device_unavailable") from exc
        guard = None if plan["evaluation_settings"].get("cold_device_lease") else native or lease
        row = measure_service_control(root, group, guard)
        require(row is not None, "device_unavailable")
        require(row["execution"]["assessment"]["verdict"] == "PASS",
                "invalid_interference_control")
        return paired_observation(root, row)

    if (_overlap(*pair.values())
            or any(row["devices"] != list(groups[s]) for s, row in pair.items())):
        pair = {slot: control(slot) for slot in pair}
    with ThreadPoolExecutor(max_workers=2) as workers:
        parallel = dict(zip(pair, workers.map(control, pair), strict=True))
    return pair, {"serial": {s: _control(row) for s, row in pair.items()},
                  "parallel": {s: _control(row) for s, row in parallel.items()}}


def _release(session):
    if not release_service_resources(session):
        raise LeaseError("Service cleanup unconfirmed")


@contextmanager
def _allocation(session, group, lease, owner):
    require(root_id(session) == owner["session_id"], "wrong_session")
    plan, state, _, _ = observe_service_records(session)
    require(state["service_controller"]["search_id"] == owner["search_id"], "wrong_search")
    native = _native_lease(plan, group)
    with ExitStack() as locks:
        if native:
            if plan.get("box_round") and not state["pending"]:
                _release(session)
            with ExitStack() as probe:
                for device in sorted(group):
                    probe.enter_context(native.acquire(device))
        else:
            recovered = locks.enter_context(lease.reserve_many(group, owner))
            if recovered and not state["pending"]:
                _release(session)
        try:
            yield bool(plan.get("box_round"))
        finally:
            _release(session)
            locks.close()


def run_search(search: PairedSearch, batches, *, devices, lease: DeviceLease,
               limits=None, calibration=None):
    """Run ordered batches of slot -> submit arguments; only exhaustion requests Final."""
    for root in search.sessions.values():
        recover_service_control(root, lease)
    groups = {slot: device_group(value) for slot, value in devices.items()}
    measure = None
    if calibration is None and limits is not None:
        calibration = {"devices": devices, "baselines": search.sessions, "limits": limits}
        measure = partial(_measure, search.sessions, groups, lease)
    record = search.start(devices=devices, calibration=calibration, measure=measure)
    original = record.get("devices", record["plan"].get("devices", devices))
    for slot in {job["slot_id"] for job in record["operations"].values()}:
        groups[slot] = device_group(original.get(slot))
    owners = {s: {"search_id": record["search_id"], "session_id": identity}
              for s, identity in record["slots"].items()}
    held = {}
    boxes = set()

    def acquire(slot):
        if slot not in held:
            if not groups.get(slot):
                raise LeaseError("No device group for slot")
            stack = resources.enter_context(ExitStack())
            if stack.enter_context(_allocation(search.sessions[slot], groups[slot],
                                               lease, owners[slot])):
                boxes.add(slot)
            held[slot] = stack
        return groups[slot]

    def submit(slot, options):
        job = search.submit(slot, acquire=acquire, defer_screening=True, **options)
        return options["operation_id"], job

    def complete(key, slot, future):
        future.result()
        if slot in boxes:
            _release(search.sessions[slot])
        search.record_result(key)

    def batch(jobs):
        with ExitStack() as pending:
            for key, job in jobs:
                if "verdict" not in job:
                    slot = job["slot_id"]
                    future = workers.submit(search.resume_round, job, acquire(slot))
                    pending.callback(complete, key, slot, future)

    with ExitStack() as resources, ThreadPoolExecutor(max_workers=2) as workers:
        for slot, owner in owners.items():
            if any(lease.protected_by(device, owner) for device in groups.get(slot, ())):
                acquire(slot)
        batch(search.outstanding(record))
        if record["phase"] == "open":
            for index, requests in enumerate(batches, 1):
                jobs = (submit(slot, options) for slot, options in requests.items())
                if record["comparison"]["status"] == "INCONCLUSIVE":
                    for job in jobs:
                        batch([job])
                else:
                    batch(jobs)
                if all(r["operation_id"] in record.get("settled_operations", ())
                       for r in requests.values()):
                    continue
                last = isinstance(batches, Sequence) and index == len(batches)
                record = search.settle(end_search=last)
        if record["phase"] != "closed":
            record = search.settle(end_search=True)
        if record["best"]:
            winner = record["best"]["slot_id"]
            for slot, stack in held.items():
                if slot != winner:
                    stack.close()
            record["final"] = search.finalize(winner, acquire=acquire)
        return record
