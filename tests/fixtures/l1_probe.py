"""Produce the same two artifacts as a measured device run and its supervisor."""

from inferrsi.harness.manager import _l1_device, _l1_worker
from inferrsi.harness.records.artifact_primitives import digest
from inferrsi.harness.records.atomic_json import durable_write_json


def finish_measurement(root, directory, receipt):
    result = {k: receipt[k] for k in ("attempt_id", "snapshot_id", "finished_at", "evidence")}
    work = root / f".private/l1-device-{result['attempt_id']}"
    work.mkdir(parents=True)
    _l1_device._publish(work, result)
    finished = {**receipt, "evidence": {
        "status": result["evidence"]["status"], "measurement_id": digest(result),
        "measured_at": result["finished_at"], "cleanup_verified": receipt["cleanup_verified"],
    }}
    durable_write_json(directory / _l1_worker.FINISHED, finished, exclusive=True)
    return finished
