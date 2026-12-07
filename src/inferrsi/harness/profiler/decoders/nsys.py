"""Replay the Nsight Systems SQLite export using only the Python standard library."""

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from ...records.profile_evidence import DecoderVersion
from .kineto import _read_events


def _events(db):
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    count = 0
    for suffix, category, name_col in (
        ("KERNEL", "kernel", "shortName"),
        ("MEMCPY", "gpu_memcpy", None),
        ("MEMSET", "gpu_memset", None),
        ("RUNTIME", "cuda_runtime", "nameId"),
        ("DRIVER", "cuda_driver", "nameId"),
        ("NVTX", "nvtx", "textId"),
    ):
        table = "NVTX_EVENTS" if suffix == "NVTX" else "CUPTI_ACTIVITY_KIND_" + suffix
        if table not in tables:
            continue
        host = category in ("nvtx", "cuda_runtime", "cuda_driver")
        lanes = "globalTid,globalTid,NULL" if host else "globalPid,streamId,deviceId"
        size = "bytes" if suffix == "MEMCPY" else "NULL"
        join = ""
        name = "NULL"
        if name_col and "StringIds" in tables:
            join = f" LEFT JOIN StringIds s ON s.id=t.{name_col}"
            name = "s.value"
        if suffix == "NVTX":
            name = f"COALESCE(t.text,{name})"
        query = f"SELECT start,end,{lanes},{size},{name} FROM {table} t{join} WHERE end>start"
        for start, end, pid, tid, device, nbytes, label in db.execute(query):
            count += 1
            if count > 2_000_000:
                raise ValueError("Nsight export exceeds the event limit")
            args = {} if host else {"device": device}
            if nbytes is not None:
                args["bytes"] = nbytes
            yield {
                "ph": "X",
                "cat": category,
                "name": label or suffix.lower(),
                "ts": start / 1000,
                "dur": (end - start) / 1000,
                "pid": (pid >> 24) if host else pid,
                "tid": tid,
                "args": args,
            }


def nsys(raw):
    if not raw.startswith(b"SQLite format 3\x00"):
        raise ValueError("expected an Nsight Systems SQLite export")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "capture.sqlite"
        path.write_bytes(raw)
        try:
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
                db.execute("PRAGMA trusted_schema=OFF")
                summary = _read_events(_events(db))
        except sqlite3.DatabaseError as error:
            raise ValueError("unsupported Nsight Systems SQLite schema") from error
    summary["decoder_version"] = DecoderVersion.NSYS.value
    summary["coverage"].update(rank=None, clock="nsys_session_us")
    return summary
