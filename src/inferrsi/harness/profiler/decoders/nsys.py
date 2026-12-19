"""Replay the Nsight Systems SQLite export using only the Python standard library."""

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from ...records.profile_evidence import DecoderVersion
from .kineto import _read_events


def _events(db, *, v2=False):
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
        where = (
            "start IS NOT NULL AND end IS NOT NULL AND ("
            "typeof(start) NOT IN ('integer','real') "
            "OR typeof(end) NOT IN ('integer','real') "
            "OR end>start)"
            if v2
            else "end>start"
        )
        query = f"SELECT start,end,{lanes},{size},{name} FROM {table} t{join} WHERE {where}"
        for start, end, pid, tid, device, nbytes, label in db.execute(query):
            count += 1
            if count > 2_000_000:
                raise ValueError("Nsight export exceeds the event limit")
            if v2:
                if type(start) not in (int, float) or type(end) not in (int, float):
                    raise ValueError("invalid Nsight Systems event timestamp")
                if host and pid is None:
                    yield {"ph": "i", "cat": category}
                    continue
                if type(pid) is not int:
                    raise ValueError("invalid Nsight Systems process or thread identifier")
                args = {}
                if not host and device is not None:
                    args["device"] = device
                decoded_pid = (pid >> 24) & 0xFFFFFF
                decoded_tid = (tid & 0xFFFFFF) if host else tid
            else:
                args = {} if host else {"device": device}
                decoded_pid = (pid >> 24) if host else pid
                decoded_tid = tid
            if nbytes is not None:
                args["bytes"] = nbytes
            yield {
                "ph": "X",
                "cat": category,
                "name": label or suffix.lower(),
                "ts": start / 1000,
                "dur": (end - start) / 1000,
                "pid": decoded_pid,
                "tid": decoded_tid,
                "args": args,
            }


def _decode_nsys(raw, *, version, v2):
    if not raw.startswith(b"SQLite format 3\x00"):
        raise ValueError("expected an Nsight Systems SQLite export")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "capture.sqlite"
        path.write_bytes(raw)
        try:
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
                db.execute("PRAGMA trusted_schema=OFF")
                summary = _read_events(_events(db, v2=v2))
        except sqlite3.DatabaseError as error:
            raise ValueError("unsupported Nsight Systems SQLite schema") from error
    summary["decoder_version"] = version.value
    summary["coverage"].update(rank=None, clock="nsys_session_us")
    return summary


def nsys(raw):
    return _decode_nsys(raw, version=DecoderVersion.NSYS, v2=False)


def nsys_v2(raw):
    return _decode_nsys(raw, version=DecoderVersion.NSYS_V2, v2=True)
