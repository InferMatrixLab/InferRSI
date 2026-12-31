"""Run one fixed pair of service sessions through calibration, rounds and Final."""

import uuid
from collections import deque
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import partial
from itertools import islice

from ...executor.device_lease import DeviceLease, LeaseError
from ...executor.serving._box_devices import service_lease_devices
from ...records.stream_pool.observation import root_id
from ...records.stream_pool.operations import read_operation
from ...records.stream_pool.projection import fields
from .. import (
    measure_service_control,
    native_service_lease,
    observe_service_records,
    recover_service_control,
    release_service_resources,
)
from .comparison import _overlap, device_group, paired_observation
from .final_evidence import require
from .search import PairedSearch, check_replays, round_identity


def _control(row):
    return {**fields(row, "revision", "run_id", "started_at", "ended_at", "windows"),
            "values": row["measurements"]["values"]}


def _measure(sessions, groups, lease, pair):
    def control(slot):
        root, group = sessions[slot], groups[slot]
        row = measure_service_control(root, group, lease)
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
    try:
        keys = service_lease_devices(session, plan, group)
        native = native_service_lease(plan, group)
    except ValueError as error:
        raise LeaseError(str(error)) from error
    with ExitStack() as locks:
        if native:
            if plan.get("box_round") and not state["pending"]:
                _release(session)
            with ExitStack() as probe:
                for device in sorted(keys):
                    probe.enter_context(native.acquire(device))
        else:
            recovered = locks.enter_context(lease.reserve_many(keys, owner))
            if recovered and not state["pending"]:
                _release(session)
        try:
            yield bool(plan.get("box_round"))
        finally:
            _release(session)
            locks.close()


def schedule(candidates: deque, slots, operations):
    """Take one batch, keeping replays and retries on their original slot."""
    batch = {}
    while candidates:
        options = candidates[0]
        key = options.get("operation_id")
        slot = operations.get(key, {}).get("slot_id")
        if slot is None and options.get("retry_of"):
            slot = next((job["slot_id"] for job in operations.values()
                         if job.get("attempt_id") == options["retry_of"]), None)
        if slot is None:
            slot = next((s for s in slots if s not in batch), None)
        if slot is None or slot in batch:
            break
        batch[slot] = {**candidates.popleft(), "operation_id": key or uuid.uuid4().hex}
    require(batch, "Round budget exhausted or no active session")
    return batch


def run_search(search: PairedSearch, batches=(), *, devices, lease: DeviceLease,
               limits=None, calibration=None, end_search=True, candidates=()):
    """Run explicit batches or pair submitted candidates after recovering native attempts."""
    seen = {}

    def remember(options):
        key = options["operation_id"]
        identity = round_identity(options)
        require(seen.setdefault(key, identity) == identity, "conflicting_operation")
        return identity

    def first_submission(options):
        key = options.get("operation_id")
        if not key:
            return True
        first = key not in seen
        remember(options)
        return first

    def batch_replays(requests):
        for slot, options in requests.items():
            yield options["operation_id"], {**remember(options), "slot_id": slot}

    candidates = [options for options in candidates if first_submission(options)]
    replays = list(seen.items())
    sequence = isinstance(batches, Sequence)
    initial = batches if sequence else ()
    if not sequence:
        previous = read_operation(search.pool)
        if previous and previous["phase"] == "open":
            batches = iter(batches)
            initial = tuple(islice(batches, 1))
    for requests in initial:
        replays.extend(batch_replays(requests))
    groups = {slot: device_group(value) for slot, value in devices.items()}
    measure = None
    if calibration is None and limits is not None:
        calibration = {"devices": devices, "baselines": search.sessions, "limits": limits}
        measure = partial(_measure, search.sessions, groups, lease)
    record = search.start(devices=devices, calibration=calibration, measure=measure,
                          lease_dir=lease.directory, replays=replays,
                          recover_control=partial(recover_service_control, lease=lease))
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
        nonlocal record
        future.result()
        if slot in boxes:
            _release(search.sessions[slot])
        record = search.record_result(key)

    def batch(jobs):
        with ExitStack() as pending:
            for key, job in jobs:
                if "verdict" not in job:
                    slot = job["slot_id"]
                    future = workers.submit(search.resume_round, job, acquire(slot))
                    pending.callback(complete, key, slot, future)

    def submissions():
        if record["phase"] == "open":
            for index, requests in enumerate(initial, 1):
                yield requests, sequence and index == len(initial) and not candidates
            if not sequence:
                for requests in batches:
                    check_replays(record, batch_replays(requests), devices)
                    yield requests, False
        if not candidates:
            return
        # Validate old receipts without letting them split an unfinished batch.
        pending = deque()
        settled = set(record.get("settled_operations", ()))
        for options in candidates:
            key = options.get("operation_id")
            if key in settled or record["phase"] != "open":
                require(key in record["operations"], "search_closed")
                search.submit(record["operations"][key]["slot_id"], **options)
            else:
                pending.append(options)
        while pending:
            requests = schedule(pending, search.round_slots(record), record["operations"])
            yield requests, not pending

    with ExitStack() as resources, ThreadPoolExecutor(max_workers=2) as workers:
        for slot, owner in owners.items():
            if any(lease.protected_by(device, owner) for device in groups.get(slot, ())):
                acquire(slot)
        batch(search.outstanding(record))
        for requests, last in submissions():
            jobs = (submit(slot, options) for slot, options in requests.items())
            if record["comparison"]["status"] == "INCONCLUSIVE":
                for job in jobs:
                    batch([job])
            else:
                batch(jobs)
            if all(r["operation_id"] in record.get("settled_operations", ())
                   for r in requests.values()):
                continue
            record = search.settle(end_search=end_search and last)
        if record["phase"] == "draining" or (end_search and record["phase"] == "open"):
            record = search.settle(end_search=end_search)
        if record["phase"] == "closed" and record["best"]:
            winner = record["best"]["slot_id"]
            for slot, stack in held.items():
                if slot != winner:
                    stack.close()
            record["final"] = search.finalize(winner, acquire=acquire)
        return record
