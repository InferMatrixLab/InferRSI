"""Bounded host submissions and serial, rank-synchronous GPU job admission."""

import re
import time
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore


class GPUQueue:
    """One host submitter per device lease. A producer can prepare its next edit meanwhile.

    Backpressure includes the running job. Submit immutable inputs or paths to
    snapshots. Retrieve each future to observe failures. Context exit drains jobs.
    """

    def __init__(self, capacity=2):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self._slots = BoundedSemaphore(capacity)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu-submit")

    def submit(self, function, *args, **kwargs):
        self._slots.acquire()
        try:
            future = self._pool.submit(function, *args, **kwargs)
        except BaseException:
            self._slots.release()
            raise
        future.add_done_callback(lambda _: self._slots.release())
        return future

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        self._pool.shutdown(wait=True, cancel_futures=kind is not None)


def next_job(queue, seen, idle, check_directory):
    """Only consume atomically published job directories, never partial writes."""
    deadline = time.monotonic() + idle
    while time.monotonic() < deadline and not (queue / "stop").exists():
        for path in sorted(queue.iterdir()):
            if path.name not in seen and re.fullmatch(r"[0-9]+-[0-9a-f]{32}", path.name):
                check_directory(path)
                return path.name
        time.sleep(0.05)
    return None


def wait_for_job(queue, seen, idle, rank, broadcast, check_directory):
    """Rank zero polls and sends heartbeats without extending the total idle deadline."""
    deadline = time.monotonic() + idle
    while True:
        message = [None]
        if rank == 0:
            pending = next_job(queue, seen, min(5.0, deadline - time.monotonic()), check_directory)
            if pending is None and time.monotonic() < deadline and not (queue / "stop").exists():
                pending = ""
            message[0] = pending
        broadcast(message, src=0)
        if message[0] != "":
            return message[0]


def serve_jobs(
    queue,
    *,
    rank,
    idle,
    epoch,
    binding,
    broadcast,
    check_directory,
    read_request,
    validate,
    evaluate,
    publish,
):
    """Serial service for a preloaded device group. A broken rank ends the lease."""
    if not epoch or not binding:
        raise ValueError("missing worker identity")
    seen = set()
    while True:
        job = wait_for_job(queue, seen, idle, rank, broadcast, check_directory)
        if job is None:
            break
        seen.add(job)
        folder = queue / job
        check_directory(folder)
        request = read_request(folder)
        if (
            request.get("job") != job
            or request.get("binding") != binding
            or request.get("epoch") != epoch
        ):
            raise RuntimeError("stale queue request")
        validate(folder, request)
        start = time.monotonic()
        response = evaluate(folder, request)
        if rank == 0:
            response["events"].append(
                dict(event="resident_job", elapsed_s=time.monotonic() - start)
            )
            publish(folder, response)
