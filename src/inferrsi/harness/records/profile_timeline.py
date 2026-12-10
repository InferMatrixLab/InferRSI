"""Build a bounded overview of an explicitly reviewed Kineto/Chrome duration trace.

The overview spans every complete duration event. It embeds no event arguments,
stacks or raw trace bytes; the original local file remains the detailed record.
"""
from __future__ import annotations

import gzip
import hashlib
import heapq
import io
import itertools
import json
import math
import os
import re
import stat
import uuid
import zlib
from functools import lru_cache
from operator import itemgetter
from pathlib import Path

from .optimization_log import append_index as _append_index
from .optimization_log import read_regular as _read_regular
from .timing_clock import recorded_time

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}")
_INDEX = "profile-captures.jsonl"
_MAX_FILE = 64 << 20
_MAX_LANES = 512
_BINS = 256


def _label(value: object, limit: int) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError("invalid profile label")
    if any(ord(c) < 32 for c in value):
        raise ValueError("invalid profile label")
    return value


def _review(value: object) -> dict:
    fields = {"title", "phase", "round", "workload_id", "comparison_key", "takeaway", "next_action"}
    optional = {"started_at", "context_ids", "timing"}
    if not isinstance(value, dict) or not fields <= value.keys() <= fields | optional:
        raise ValueError("profile review fields do not match the contract")
    n = value["round"]
    if not ((value["phase"] == "baseline" and n is None) or
            (value["phase"] == "candidate" and type(n) is int and 1 <= n <= 10000)):
        raise ValueError("baseline precedes round 1; a candidate needs its round number")
    for k in fields - {"round", "phase"}:
        _label(value[k], 1400 if k in {"takeaway", "next_action"} else 180)
    _review_history(value)
    return value


def _review_history(value: dict) -> None:
    if "started_at" in value:
        recorded_time(value["started_at"])
    if "context_ids" in value:
        ids = value["context_ids"]
        if ("started_at" not in value or not isinstance(ids, list) or len(ids) > 64
                or not all(isinstance(i, str) and _ID.fullmatch(i) for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("expected unique capture context IDs and a profile start time")
    if "timing" in value:
        timing = value["timing"]
        if not isinstance(timing, dict) or set(timing) != {"basis", "stages_ms"}:
            raise ValueError("expected a timing basis and named stages in milliseconds")
        _label(timing["basis"], 240)
        stages = timing["stages_ms"]
        if not isinstance(stages, dict) or not 1 <= len(stages) <= 128:
            raise ValueError("expected 1 to 128 named stages")
        for name, ms in stages.items():
            _label(name, 180)
            if type(ms) not in (int, float) or not 0 <= ms < 1e18:
                raise ValueError("expected a finite non-negative stage duration")


def _profile_path(root: Path, name: str) -> Path:
    # Only accept an explicitly named file directly under the campaign's profiles/ directory.
    if not isinstance(name, str) or not re.fullmatch(
        r"profiles/[A-Za-z0-9][A-Za-z0-9_.-]{0,119}\.json(?:\.gz)?", name
    ):
        raise ValueError("profile must be profiles/<name>.json or .json.gz")
    path = root / name
    if path.parent.resolve() != root / "profiles":
        raise ValueError("invalid profile directory")
    return path


def _raw(path: Path) -> bytes:
    raw = _read_regular(path, _MAX_FILE)
    if len(raw) > _MAX_FILE:
        raise ValueError("profile exceeds the stored size limit")
    return raw


def _file_version(path: Path) -> tuple[int, ...]:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or not info.st_ino or info.st_size > _MAX_FILE:
        raise ValueError("unsafe or oversized profile")
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


@lru_cache(maxsize=32)
def _overview_digest(path: Path, version: tuple[int, ...]) -> str:
    digest = hashlib.sha256(_raw(path)).hexdigest()
    if _file_version(path) != version:
        raise ValueError("profile changed during verification")
    return digest


def _entries(root: Path) -> list:
    try:
        raw = _read_regular(root / _INDEX, 128 << 10)
    except FileNotFoundError:
        return []
    lines = raw.splitlines()
    if len(raw) > 128 << 10 or len(lines) > 16:
        raise ValueError("profile index exceeds its limit")
    return [json.loads(line) for line in lines]


def _kind(cat: str) -> str:
    if "user_annotation" in cat:
        return "stage"
    return "gpu" if cat == "kernel" or cat.startswith("gpu_") else "cpu"


def _duration(e: object) -> bool:
    if not isinstance(e, dict) or e.get("ph") != "X":
        return False
    t, d = e.get("ts"), e.get("dur")
    return (type(t) in (float, int) and type(d) in (float, int)
            and -1e18 < t < 1e18 and 0 < d < 1e18 and t + d > t)


def _lane(e: dict) -> tuple:
    # pid/tid may be strings in Chrome traces; do not retain arbitrary nested metadata.
    return (_kind(str(e.get("cat", ""))), str(e.get("pid", "?"))[:48], str(e.get("tid", "?"))[:48])


def _invalid_constant(token):
    raise ValueError(f"invalid JSON number {token}")


_WS_RE = re.compile(r"\s*")
_JSON_WS_RE = re.compile(r"[ \t\n\r]*")
_STR_PLAIN = re.compile(r'[^"\\\x00-\x1f]+')
_HEX4 = re.compile(r"[0-9a-fA-F]{4}")
# Reader limits and internal batch sizes (independent of campaign acceptance thresholds).
# 256 KiB reads amortize stream I/O; 24 KiB event batches stay below CPython's gen0 GC threshold;
# 64 KiB skip batches cap peak memory during field skipping; depth 32 bounds skip recursion.
_MAX_TOTAL_CHARS = 1 << 30
_MAX_ENTRY_CHARS = 8 << 20
_READ_CHUNK = 262_144
_BATCH_CHARS = 24_576
_SKIP_BATCH_CHARS = 65_536
_MAX_SKIP_DEPTH = 32


class _TraceReader:
    """Incremental JSON reader. Decode one top-level field or bounded event batch at a time."""

    def __init__(self, stream, *, strict=False):
        self.stream = stream
        self.buf = ""
        self.pos = 0
        self.read_chars = 0
        self.eof = False
        self.decoder = (json.JSONDecoder(parse_constant=_invalid_constant) if strict
                        else json.JSONDecoder())
        self._scan_once = self.decoder.scan_once

    def _offset(self):
        return self.read_chars - len(self.buf) + self.pos

    def more(self, min_grow=0):
        if self.pos:
            self.buf = self.buf[self.pos:]
            self.pos = 0
        if self.eof:
            return False
        if len(self.buf) > _MAX_ENTRY_CHARS:
            raise ValueError("decoded profile or single entry exceeds its limit")
        if min_grow <= _READ_CHUNK:
            chunk = self.stream.read(_READ_CHUNK)
            if not chunk:
                self.eof = True
                return False
            self.read_chars += len(chunk)
            if self.read_chars > _MAX_TOTAL_CHARS:
                raise ValueError("decoded profile or single entry exceeds its limit")
            self.buf = self.buf + chunk if self.buf else chunk
            return True
        target = min(min_grow, _MAX_ENTRY_CHARS + 1)
        parts = [self.buf] if self.buf else []
        total = len(self.buf)
        got = False
        while total < target:
            chunk = self.stream.read(min(_READ_CHUNK, target - total))
            if not chunk:
                self.eof = True
                break
            got = True
            self.read_chars += len(chunk)
            if self.read_chars > _MAX_TOTAL_CHARS:
                raise ValueError("decoded profile or single entry exceeds its limit")
            parts.append(chunk)
            total += len(chunk)
        if got:
            self.buf = "".join(parts)
        return got

    def peek(self):
        while True:
            buf = self.buf
            pos = self.pos
            n = len(buf)
            if pos < n:
                ch = buf[pos]
                if " " < ch < "\x7f":
                    return ch
                if ch == " ":
                    nxt = pos + 1
                    if nxt < n and " " < buf[nxt] < "\x7f":
                        self.pos = nxt
                        return buf[nxt]
                if ch.isspace():
                    pos = _WS_RE.match(buf, pos).end()
                    self.pos = pos
                    if pos < n:
                        return buf[pos]
                else:
                    return ch
            if not self.more():
                return ""

    def _peek_json(self):
        while True:
            buf = self.buf
            pos = self.pos
            n = len(buf)
            if pos < n:
                ch = buf[pos]
                if ch not in " \t\n\r":
                    return ch
                pos = _JSON_WS_RE.match(buf, pos).end()
                self.pos = pos
                if pos < n:
                    return buf[pos]
            if not self.more():
                return ""

    def _token_json(self, expected):
        if self._peek_json() != expected:
            raise ValueError("invalid Chrome trace JSON")
        self.pos += 1

    def token(self, expected):
        if self.peek() != expected:
            raise ValueError("invalid Chrome trace JSON")
        self.pos += 1

    def _value_at_pos(self):
        retries = 0
        while True:
            buf = self.buf
            pos = self.pos
            try:
                value, stop = self._scan_once(buf, pos)
                if stop < len(buf) or not isinstance(value, (int, float)):
                    if stop - pos > _MAX_ENTRY_CHARS:
                        raise ValueError("decoded profile or single entry exceeds its limit")
                    self.pos = stop
                    return value
            except (json.JSONDecodeError, StopIteration):
                pass
            retries += 1
            grow = (
                min(_MAX_ENTRY_CHARS + 1, max(_READ_CHUNK, len(self.buf) * 2))
                if retries >= 2
                else 0
            )
            if not self.more(grow):
                value, stop = self.decoder.raw_decode(self.buf, self.pos)
                if stop - self.pos > _MAX_ENTRY_CHARS:
                    raise ValueError("decoded profile or single entry exceeds its limit")
                self.pos = stop
                return value

    def value(self):
        if not self.peek():
            raise ValueError("truncated profile")
        return self._value_at_pos()

    def _check_entry_budget(self, start_offset, budget):
        if self._offset() - start_offset > budget:
            raise ValueError("decoded profile or single entry exceeds its limit")

    def _skip_string(self, start_offset, budget):
        self.pos += 1
        while True:
            if self.pos >= len(self.buf) and not self.more():
                raise ValueError("truncated profile")
            buf = self.buf
            pos = self.pos
            n = len(buf)
            match = _STR_PLAIN.match(buf, pos)
            if match is not None:
                pos = match.end()
                self.pos = pos
                self._check_entry_budget(start_offset, budget)
                if pos >= n:
                    continue
            ch = buf[pos]
            if ch == '"':
                self.pos = pos + 1
                self._check_entry_budget(start_offset, budget)
                return
            if ch == "\\":
                while pos + 6 > n and not self.eof:
                    self.more()
                    buf = self.buf
                    pos = self.pos
                    n = len(buf)
                if pos + 2 > n:
                    raise ValueError("truncated profile")
                esc = buf[pos + 1]
                if esc in '"\\/bfnrt':
                    self.pos = pos + 2
                elif esc == "u" and pos + 6 <= n and _HEX4.match(buf, pos + 2):
                    self.pos = pos + 6
                else:
                    raise ValueError("invalid Chrome trace JSON")
                self._check_entry_budget(start_offset, budget)
                continue
            raise ValueError("invalid Chrome trace JSON")

    def _skip_container(self, start_offset, budget, depth, opener, closer, sep_a, sep_b):
        self.pos += 1
        self._check_entry_budget(start_offset, budget)
        if self._peek_json() == closer:
            self.pos += 1
            self._check_entry_budget(start_offset, budget)
            return
        fail_until = -1
        is_object = opener == "{"
        while True:
            if len(self.buf) - self.pos < _SKIP_BATCH_CHARS and not self.eof:
                self.more()
            if not self._peek_json():
                raise ValueError("truncated profile")
            cur_offset = self._offset()
            if cur_offset - start_offset > budget:
                raise ValueError("decoded profile or single entry exceeds its limit")
            buf = self.buf
            pos = self.pos
            win_end = min(len(buf), pos + _SKIP_BATCH_CHARS)
            if cur_offset >= fail_until:
                cut = buf.rfind(sep_a, pos, win_end)
                if cut == -1:
                    cut = buf.rfind(sep_b, pos, win_end)
                if cut == -1:
                    cut = buf.rfind("},\n", pos, win_end)
                if cut == -1:
                    cut = buf.rfind("},\r", pos, win_end)
                if cut != -1:
                    wrapped = opener + buf[pos:cut + 1] + closer
                    try:
                        _, stop = self._scan_once(wrapped, 0)
                    except (json.JSONDecodeError, StopIteration):
                        fail_until = self.read_chars - len(buf) + cut + 1
                    else:
                        if stop < len(wrapped):
                            self.pos = pos + stop - 1
                            self._check_entry_budget(start_offset, budget)
                            return
                        self.pos = cut + 1
                        self._check_entry_budget(start_offset, budget)
                        nxt = self._peek_json()
                        if nxt == closer:
                            self.pos += 1
                            self._check_entry_budget(start_offset, budget)
                            return
                        if nxt == ",":
                            self.pos += 1
                            if self._peek_json() == closer:
                                raise ValueError("invalid Chrome trace JSON")
                            continue
                        raise ValueError("invalid Chrome trace JSON")
                elif win_end == len(buf) or buf.find(closer, pos, win_end) != -1:
                    try:
                        _, stop = self._scan_once(opener + buf[pos:win_end], 0)
                    except (json.JSONDecodeError, StopIteration):
                        fail_until = self.read_chars - len(buf) + win_end
                    else:
                        self.pos = pos + stop - 1
                        self._check_entry_budget(start_offset, budget)
                        return
                else:
                    comma = buf.rfind(",", pos, win_end)
                    if comma > pos:
                        wrapped = opener + buf[pos:comma] + closer
                        try:
                            _, stop = self._scan_once(wrapped, 0)
                        except (json.JSONDecodeError, StopIteration):
                            fail_until = self.read_chars - len(buf) + comma + 1
                        else:
                            if stop < len(wrapped):
                                self.pos = pos + stop - 1
                                self._check_entry_budget(start_offset, budget)
                                return
                            self.pos = comma + 1
                            self._check_entry_budget(start_offset, budget)
                            nxt = self._peek_json()
                            if nxt == closer:
                                raise ValueError("invalid Chrome trace JSON")
                            if not nxt:
                                raise ValueError("truncated profile")
                            continue
                    else:
                        fail_until = self.read_chars - len(buf) + max(pos + 1, win_end - 3)
            if is_object:
                if self._peek_json() != '"':
                    raise ValueError("invalid Chrome trace JSON")
                self._skip_string(start_offset, budget)
                self._token_json(":")
            self._skip_any(start_offset, budget, depth + 1)
            self._check_entry_budget(start_offset, budget)
            nxt = self._peek_json()
            if nxt == closer:
                self.pos += 1
                self._check_entry_budget(start_offset, budget)
                return
            if nxt == ",":
                self.pos += 1
                if self._peek_json() == closer:
                    raise ValueError("invalid Chrome trace JSON")
                continue
            raise ValueError("invalid Chrome trace JSON")

    def _skip_any(self, start_offset, budget, depth):
        ch = self._peek_json()
        if not ch:
            raise ValueError("truncated profile")
        self._check_entry_budget(start_offset, budget)
        if ch == '"':
            self._skip_string(start_offset, budget)
            return
        if depth < _MAX_SKIP_DEPTH:
            if ch == "{":
                self._skip_container(start_offset, budget, depth, "{", "}", '}, "', '},"')
                return
            if ch == "[":
                self._skip_container(start_offset, budget, depth, "[", "]", "}, {", "},{")
                return
        self._value_at_pos()
        self._check_entry_budget(start_offset, budget)

    def skip_value(self):
        if not self._peek_json():
            raise ValueError("truncated profile")
        self._skip_any(self._offset(), _MAX_ENTRY_CHARS, 0)

    def iter_array_batches(self):
        self.token("[")
        count = 0
        fail_until = -1
        scan_once = self._scan_once
        while self.peek() != "]":
            if len(self.buf) - self.pos < _BATCH_CHARS and not self.eof:
                self.more()
            buf = self.buf
            pos = self.pos
            cur_offset = self.read_chars - len(buf) + pos
            if cur_offset >= fail_until:
                win_end = min(len(buf), pos + _BATCH_CHARS)
                cut = buf.rfind("}, {", pos, win_end)
                if cut == -1:
                    cut = buf.rfind("},{", pos, win_end)
                if cut == -1:
                    cut = buf.rfind("},\n", pos, win_end)
                if cut == -1:
                    cut = buf.rfind("},\r", pos, win_end)
                if cut != -1:
                    wrapped = "[" + buf[pos:cut + 1] + "]"
                    try:
                        items, stop = scan_once(wrapped, 0)
                    except (json.JSONDecodeError, StopIteration):
                        fail_until = self.read_chars - len(buf) + cut + 1
                    else:
                        new_count = count + len(items)
                        if new_count > 2_000_000:
                            limit = 2_000_000 - count
                            if limit > 0:
                                yield items[:limit]
                            raise ValueError("profile exceeds two million trace events")
                        count = new_count
                        if stop < len(wrapped):
                            self.pos = pos + stop - 2
                            yield items
                            break
                        self.pos = cut + 1
                        yield items
                        nxt = self.peek()
                        if nxt == "]":
                            break
                        if nxt == ",":
                            self.pos += 1
                            if self.peek() == "]":
                                raise ValueError("trailing comma in trace event array")
                            continue
                        raise ValueError("invalid Chrome trace JSON")
                else:
                    comma = buf.rfind(",", pos, win_end)
                    if comma > pos:
                        wrapped = "[" + buf[pos:comma] + "]"
                        try:
                            items, stop = scan_once(wrapped, 0)
                        except (json.JSONDecodeError, StopIteration):
                            fail_until = self.read_chars - len(buf) + comma + 1
                        else:
                            new_count = count + len(items)
                            if new_count > 2_000_000:
                                limit = 2_000_000 - count
                                if limit > 0:
                                    yield items[:limit]
                                raise ValueError("profile exceeds two million trace events")
                            count = new_count
                            if stop < len(wrapped):
                                self.pos = pos + stop - 2
                                yield items
                                break
                            self.pos = comma + 1
                            yield items
                            if self.peek() == "]":
                                raise ValueError("trailing comma in trace event array")
                            continue
                    else:
                        fail_until = self.read_chars - len(buf) + max(pos + 1, win_end - 3)
            count += 1
            if count > 2_000_000:
                raise ValueError("profile exceeds two million trace events")
            yield (self.value(),)
            nxt = self.peek()
            if nxt == "]":
                break
            if nxt != ",":
                raise ValueError("invalid Chrome trace JSON")
            self.pos += 1
            if self.peek() == "]":
                raise ValueError("trailing comma in trace event array")
        self.token("]")


def _event_batches(stream, *, metadata=None):
    r = _TraceReader(stream, strict=metadata is not None)
    seen = set()

    def read_field(key):
        if metadata is not None and key in metadata:
            value = r.value()
            if key in seen:
                raise ValueError("duplicate trace metadata field")
            seen.add(key)
            metadata[key] = value
        else:
            r.skip_value()

    wrapped = r.peek() == "{"
    if wrapped:
        r.token("{")
        while r.peek() != "}":
            key = r.value()
            if metadata is not None and not isinstance(key, str):
                raise ValueError("expected a trace object key")
            r.token(":")
            if key == "traceEvents":
                break
            read_field(key)
            if r.peek() == "}":
                break
            r.token(",")
    yield from r.iter_array_batches()
    if wrapped:
        while r.peek() == ",":
            r.token(",")
            key = r.value()
            if metadata is not None and (not isinstance(key, str) or key == "traceEvents"):
                raise ValueError("invalid or duplicate trace object key")
            r.token(":")
            read_field(key)
        r.token("}")
    if r.peek():
        raise ValueError("unexpected trailing profile data")


def _events(stream, *, metadata=None):
    return itertools.chain.from_iterable(_event_batches(stream, metadata=metadata))


def _iter_profile_event_batches(raw: bytes, compressed: bool, *, metadata: dict | None = None):
    source = io.BytesIO(raw)
    binary = gzip.GzipFile(fileobj=source) if compressed else source
    with io.TextIOWrapper(binary, encoding="utf-8-sig") as stream:
        yield from _event_batches(stream, metadata=metadata)


def iter_profile_events(raw: bytes, compressed: bool, *, metadata: dict | None = None):
    """Stream the events of one Chrome trace through the bounded JSON reader."""
    return itertools.chain.from_iterable(
        _iter_profile_event_batches(raw, compressed, metadata=metadata)
    )


def compile_profile_trace(raw: bytes, compressed: bool) -> tuple[dict, bytes]:
    names, lanes, rows = {}, {}, []
    counts = []
    lane_cache = {}
    names_get = names.get
    lanes_get = lanes.get
    cache_get = lane_cache.get
    rows_append = rows.append
    start = math.inf
    end = -math.inf
    for batch in _iter_profile_event_batches(raw, compressed):
        for e in batch:
            if type(e) is not dict and not isinstance(e, dict):
                continue
            if e.get("ph") != "X":
                continue
            t = e.get("ts")
            d = e.get("dur")
            tt = type(t)
            td = type(d)
            if (tt is not float and tt is not int) or (td is not float and td is not int):
                continue
            if not (-1e18 < t < 1e18 and 0 < d < 1e18):
                continue
            te = t + d
            if not (te > t):
                continue
            cat = e.get("cat", "")
            pid = e.get("pid", "?")
            tid = e.get("tid", "?")
            if (
                type(cat) is str
                and (type(pid) is str or type(pid) is int)
                and (type(tid) is str or type(tid) is int)
            ):
                cache_key = (cat, pid, tid)
                lane_idx = cache_get(cache_key)
                if lane_idx is None:
                    identity = (
                        _kind(cat),
                        pid[:48] if type(pid) is str else str(pid)[:48],
                        tid[:48] if type(tid) is str else str(tid)[:48],
                    )
                    lane_idx = lanes_get(identity)
                    if lane_idx is None:
                        if len(lanes) >= _MAX_LANES:
                            raise ValueError("profile exceeds 512 lanes")
                        lane_idx = len(lanes)
                        lanes[identity] = lane_idx
                        counts.append(0)
                    if len(lane_cache) < 4096:
                        lane_cache[cache_key] = lane_idx
            else:
                identity = (_kind(str(cat)), str(pid)[:48], str(tid)[:48])
                lane_idx = lanes_get(identity)
                if lane_idx is None:
                    if len(lanes) >= _MAX_LANES:
                        raise ValueError("profile exceeds 512 lanes")
                    lane_idx = len(lanes)
                    lanes[identity] = lane_idx
                    counts.append(0)
            counts[lane_idx] += 1
            name = e.get("name", "unnamed")
            if type(name) is not str:
                name = str(name)
            name_idx = names_get(name)
            if name_idx is None:
                name_idx = len(names)
                names[name] = name_idx
            if t < start:
                start = t
            if te > end:
                end = te
            rows_append((lane_idx, name_idx, t, d))
    if not rows:
        raise ValueError("trace has no complete duration events")
    span = end - start
    lane_names, event_names = list(lanes), list(names)

    # Only sampled events and the top GPU statistics need overview labels.
    @lru_cache(maxsize=None)
    def overview_name(index: int) -> dict:
        name = event_names[index]
        if len(name) <= 220:
            return {"name": name}
        digest = hashlib.sha256(name.encode("utf-8", errors="surrogatepass")).hexdigest()
        return {"name": name[:145] + "…" + name[-60:] + " · " + digest[:10], "name_sha256": digest}

    keep = {i for kind in ("stage", "gpu", "cpu")
            for i in sorted((j for j in range(len(lane_names)) if lane_names[j][0] == kind),
                            key=lambda j: (-counts[j], j))[:7]}
    tracks = {}
    lane_bins = []
    lane_longest = []
    lane_is_gpu = []
    for lane_idx, (kind, pid, tid) in enumerate(lane_names):
        lane = (kind, pid, tid) if lane_idx in keep else (kind, "*", "*")
        track = tracks.get(lane)
        if track is None:
            track = ([0] * (_BINS + 1), [])
            tracks[lane] = track
        lane_bins.append(track[0])
        lane_longest.append(track[1])
        lane_is_gpu.append(kind == "gpu")

    gpu_time, gpu_calls = {}, {}
    gpu_time_get = gpu_time.get
    heappush = heapq.heappush
    heapreplace = heapq.heapreplace
    ceil = math.ceil
    n_bins = _BINS
    max_lo = n_bins - 1
    for i, (lane_idx, name_idx, ts, dur) in enumerate(rows):
        bins = lane_bins[lane_idx]
        longest = lane_longest[lane_idx]
        lo = int((ts - start) / span * n_bins)
        if lo < 0:
            lo = 0
        elif lo > max_lo:
            lo = max_lo
        hi = ceil((ts + dur - start) / span * n_bins)
        if hi <= lo:
            hi = lo + 1
        elif hi > n_bins:
            hi = n_bins
        bins[lo] += 1
        bins[hi] -= 1
        if len(longest) < 80:
            heappush(longest, (dur, i, ts, name_idx))
        elif dur >= longest[0][0]:
            heapreplace(longest, (dur, i, ts, name_idx))
        if lane_is_gpu[lane_idx]:
            prev = gpu_time_get(name_idx)
            if prev is None:
                gpu_time[name_idx] = dur
                gpu_calls[name_idx] = 1
            else:
                gpu_time[name_idx] = prev + dur
                gpu_calls[name_idx] += 1
    overview = []
    for (kind, pid, tid), (bins, longest) in sorted(tracks.items()):
        running = 0
        for j in range(_BINS):
            running += bins[j]
            bins[j] = running
        overview.append({"name": f"{kind} {pid}:{tid}" if pid != "*" else f"{kind} (other lanes)",
                         "kind": kind, "bins": bins[:-1],
                         "events": [{**overview_name(k), "ts_us": t, "dur_us": d}
                                    for d, _, t, k in sorted(longest, key=itemgetter(2))]})
    top_gpu = heapq.nlargest(10, gpu_time.items(), key=itemgetter(1))
    summary = {"start_us": start, "duration_us": span, "event_count": len(rows),
               "displayed_event_count": sum(len(t["events"]) for t in overview), "tracks": overview,
               "stats": [{**overview_name(k), "total_us": us, "count": gpu_calls[k]}
                         for k, us in top_gpu]}
    full = {"names": event_names, "lanes": [{"name": f"{k} {p}:{t}", "kind": k}
                                            for k, p, t in lane_names], "events": rows}
    payload = json.dumps(full, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()
    if len(payload) > 128 << 20:
        raise ValueError("compiled event table exceeds its limit")
    # GzipFile writes a neutral OS header on all supported Python versions.
    # The digest identifies these exact bytes, including the gzip header.
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", compresslevel=3, mtime=0) as stream:
        stream.write(payload)
    return summary, buffer.getvalue()


def chrome_trace_overview(raw: bytes, *, compressed: bool) -> dict:
    """Preserve the overview and gzip error semantics of both Chrome v1 decoders."""
    try:
        overview, _ = compile_profile_trace(raw, compressed)
    except (EOFError, gzip.BadGzipFile, zlib.error) as exc:
        raise ValueError("invalid compressed profile") from exc
    return overview


def publish_immutable_profile_artifact(path: Path, data: bytes) -> None:
    # Content-addressed artifacts are never replaced. Publish by hard link.
    tmp = path.with_name("." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("xb") as f:
            f.write(data)
        try:
            os.link(tmp, path)
        except FileExistsError:
            if _read_regular(path, len(data)) != data:
                raise ValueError("existing profile artifact does not match its digest") from None
    finally:
        tmp.unlink(missing_ok=True)


def attach_profile(root: Path, *, capture_id: str, source: str, review: Path) -> dict:
    root = Path(root).resolve()
    if not (root / "campaign.json").is_file() or not _ID.fullmatch(capture_id):
        raise ValueError("expected a campaign and a safe profile ID")
    entries = _entries(root)
    if len(entries) >= 16 or any(e.get("id") == capture_id for e in entries):
        raise ValueError("profile limit reached or ID already in use")
    raw_review = _read_regular(review, 16384)
    if len(raw_review) > 16384:
        raise ValueError("profile review exceeds its limit")
    meta = _review(json.loads(raw_review))
    raw = _raw(_profile_path(root, source))
    digest = hashlib.sha256(raw).hexdigest()
    try:
        summary, full = compile_profile_trace(raw, source.endswith(".gz"))
    except EOFError as exc:
        raise ValueError("truncated compressed profile") from exc
    compact_hash = hashlib.sha256(full).hexdigest()
    compact = f"profiles/{compact_hash}.events.json.gz"
    publish_immutable_profile_artifact(root / compact, full)
    details = {**meta, "id": capture_id, **summary,
               "source": {"path": source, "sha256": digest, "events_path": compact,
                          "events_sha256": compact_hash}}
    body = json.dumps(details, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    summary_hash = hashlib.sha256(body).hexdigest()
    publish_immutable_profile_artifact(root / "profiles" / f"{summary_hash}.summary.json", body)
    entry = {"id": capture_id, "summary_sha256": summary_hash}
    _append_index(root / _INDEX, (json.dumps(entry) + "\n").encode())
    return entry


def _verified_summary(root, entry):
    digest = entry["summary_sha256"]
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid summary digest")
    if not _ID.fullmatch(entry["id"]) or (root / "profiles").resolve() != root / "profiles":
        raise ValueError("invalid profile reference")
    raw = _read_regular(root / "profiles" / f"{digest}.summary.json", 4 << 20)
    if len(raw) > 4 << 20 or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("summary unavailable")
    summary = json.loads(raw)
    if summary["id"] != entry["id"]:
        raise ValueError("profile identity mismatch")
    _review_history(summary)
    ref = summary["source"]
    if (not isinstance(ref["events_sha256"], str)
            or not re.fullmatch("[0-9a-f]{64}", ref["events_sha256"])
            or ref["events_path"] != f"profiles/{ref['events_sha256']}.events.json.gz"):
        raise ValueError("invalid compact trace")
    return summary


def read_profiles(root: Path, *, events_digest: str | None = None) -> tuple[list[dict], list[str]]:
    """Verify registered captures. Rehash the selected source when opening its event table."""
    captures, missing = [], []
    root = root.resolve()
    try:
        entries = _entries(root)
    except (OSError, ValueError, TypeError, RecursionError):
        return [], ["profile index unavailable"]
    for entry in entries:
        try:
            summary = _verified_summary(root, entry)
            ref = summary["source"]
            if events_digest is not None and ref["events_sha256"] != events_digest:
                continue
            path = _profile_path(root, ref["path"])
            if events_digest is None:
                actual = _overview_digest(path, _file_version(path))
            else:
                actual = hashlib.sha256(_raw(path)).hexdigest()
            if actual != ref["sha256"]:
                raise ValueError("raw profile hash mismatch")
            captures.append(summary)
            if events_digest is not None:
                break
        except (OSError, ValueError, KeyError, TypeError, EOFError, RecursionError):
            label = entry.get("id") if isinstance(entry, dict) else None
            missing.append(label[:120] if isinstance(label, str) else "invalid profile")
    return captures, missing


def profile_event_table(root: Path, digest: str) -> bytes | None:
    """Only serve the registered, hash-verified projection, never raw trace arguments."""
    profiles, _ = read_profiles(root, events_digest=digest)
    if profiles:
        try:
            raw = _raw(_profile_path(root.resolve(), f"profiles/{digest}.events.json.gz"))
            if hashlib.sha256(raw).hexdigest() == digest:
                return raw
        except (OSError, ValueError):
            pass
    return None
