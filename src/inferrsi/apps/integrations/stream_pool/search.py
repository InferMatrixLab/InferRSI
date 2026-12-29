"""Connect CLI candidate groups to the paired service driver."""

import os
from functools import partial
from pathlib import Path

from ....harness.records.stream_pool.operations import read_operation
from ....harness.records.stream_pool.projection import fields


def _lease(directory, sessions, devices):
    from ....harness.executor.device_lease import (
        BOX_LEASE_DIR_ENV,
        DeviceLease,
        resolve_box_lease_dir,
    )
    from ....harness.manager import native_service_lease, observe_service_records
    from ....harness.manager.stream_pool.comparison import device_group

    if BOX_LEASE_DIR_ENV not in os.environ:
        if directory is None:
            raise ValueError(f"Specify --lease-dir or set {BOX_LEASE_DIR_ENV}")
        return DeviceLease(directory)
    shared = resolve_box_lease_dir()
    if directory is not None and directory.resolve() != shared:
        # Only native Cold and Box sessions take their own locks.
        for slot, root in sessions.items():
            plan = observe_service_records(root)[0]
            if native_service_lease(plan, device_group(devices[slot])) is None:
                raise ValueError(f"Pool lease directory does not match {BOX_LEASE_DIR_ENV}")
    return DeviceLease(directory or shared)


def _search(pool, record, args):
    from ....harness.executor.device_lease import LeaseError
    from ....harness.manager.stream_pool.comparison import device_group
    from ....harness.manager.stream_pool.parallel import run_search
    from ....harness.manager.stream_pool.search import PairedSearch
    from ...workflows.session import run

    candidates = args.candidates or []
    for candidate in candidates:
        if "hypothesis" not in candidate:
            raise ValueError("Each --candidate needs a --hypothesis")
        candidate["candidate"] = candidate["candidate"].absolute()

    slots = args.slot or []
    sessions = {name: Path(root).resolve() for name, root, _ in slots}
    if len(sessions) != len(slots):
        raise ValueError("Duplicate --slot name")
    devices = {name: group for name, _, group in slots}
    lease_dir = args.lease_dir
    limits = {metric: {"bias": float(bias), "interference": float(interference)}
              for metric, bias, interference in args.calibration_limit or []}
    if record:
        plan = record["plan"]
        bound = record.get("devices", plan.get("devices", devices))
        for name, root in sessions.items():
            if (name not in record["slots"]
                    or ("sessions" in record and root != Path(record["sessions"][name]))
                    or device_group(devices[name]) != device_group(bound.get(name))):
                raise ValueError("--slot conflicts with the bound session or device group")
        if "sessions" in record:
            sessions = {s: Path(record["sessions"][s]) for s in plan["order"]}
        devices = bound
        if "lease_dir" in record:
            if lease_dir is not None and lease_dir.resolve() != Path(record["lease_dir"]):
                raise ValueError("--lease-dir conflicts with the bound lease directory")
            lease_dir = Path(record["lease_dir"])
        if "limits" in plan and any(plan["limits"].get(k) != v for k, v in limits.items()):
            raise ValueError("--calibration-limit conflicts with the frozen calibration")
    if len(sessions) != 2:
        raise ValueError("Initialize with two --slot NAME SESSION DEVICES groups")
    search = PairedSearch(pool, sessions, run=partial(run, project=None))
    try:
        lease = _lease(lease_dir, sessions, devices)
        if not record:
            pool.mkdir(parents=True, exist_ok=True)
        return run_search(search, candidates=candidates, devices=devices, lease=lease,
                          limits=limits or None, end_search=args.finish)
    except LeaseError as exc:
        raise ValueError(str(exc)) from exc


def run(args) -> dict:
    pool = args.pool_root or os.environ.get("INFERRSI_POOL_ROOT")
    if not pool:
        raise ValueError("Specify --pool-root or set INFERRSI_POOL_ROOT")
    pool = Path(pool).absolute()
    record = read_operation(pool)
    if record is not None and "search_id" not in record:
        raise ValueError("Expected a paired search pool")
    if args.pool_action == "search":
        record = _search(pool, record, args)
    if record is None:
        raise ValueError("unknown_search")
    return {
        **fields(record, "search_id", "phase", "comparison", "settled_operations", "best", "final"),
        "operations": {
            key: fields(job, "slot_id", "candidate", "hypothesis", "retry_of", "attempt_id",
                        "round_number", "verdict", "values")
            for key, job in record["operations"].items()
        },
    }
