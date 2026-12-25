"""Host-only admission for synchronous, single-group, non-speculative scheduling.

The parent owns the prompt, token tape and cancellation plan. Each observation
is checked before the next model response becomes visible to the worker.
"""

import time
from collections import Counter
from dataclasses import dataclass, field

from ...records.artifact_primitives import sha256
from ...records.stream_pool.candidates import register
from ...records.stream_pool.receipts import content


class MissingEvidence(ValueError):
    """The witness is incomplete, so no positive or negative conclusion is possible."""


class Violation(ValueError):
    """A specific request or scheduler invariant was contradicted by observed data."""

    def __init__(self, reason, request=None):
        super().__init__(reason)
        self.request = request


def require(condition, reason):
    if not condition:
        raise MissingEvidence(reason)


def _integer(value, minimum=0):
    require(type(value) is int and value >= minimum, "invalid counter")
    return value


def _ids(values):
    require(isinstance(values, list), "missing ID list")
    for value in values:
        _integer(value)
    return values


def _frame(event, *fields):
    require(isinstance(event, dict) and set(fields) <= event.keys(), "missing evidence fields")


def _table(event, *, physical=False):
    """Validate the complete observation before attributing any fault to the scheduler."""
    _frame(event, "blocks", "refs", "free")
    _integer(event["free"])
    require(isinstance(event["blocks"], dict) and isinstance(event["refs"], dict),
            "missing block evidence")
    for ids in event["blocks"].values():
        _ids(ids)
    for name, count in event["refs"].items():
        require(isinstance(name, str) and name.isdecimal(), "invalid block identity")
        if physical and type(count) is int and count < 0:
            raise Violation("double_release")
        _integer(count, 1)


def _inventory(value):
    _frame(value, "usable", "reserved", "free")
    usable = _ids(value["usable"])
    reserved = _ids(value["reserved"])
    require(len(set(usable + reserved)) == len(usable) + len(reserved),
            "ambiguous physical inventory")
    return set(usable), set(reserved), _integer(value["free"])


def _tree(root):
    """Compare the complete source trees, including unauthorized added files."""
    require(root.is_dir() and not root.is_symlink(), "missing source tree")
    files = {}
    for path in root.rglob("*"):
        require(not path.is_symlink(), "symbolic source path")
        if not path.is_dir():
            require(path.is_file() and path.stat().st_nlink == 1, "aliased source")
            files[path.relative_to(root).as_posix()] = sha256(path)
    return files


def admit_host_snapshot(original, candidate, relative, validate_change, *, overlay=None):
    baseline = _tree(original)
    observed = _tree(candidate)
    require(relative in baseline and relative.endswith(".py"), "unknown host source")
    enrolled = overlay or relative
    digest = observed.get(enrolled)
    expected = baseline if overlay is None else {}
    require(digest is not None and observed == expected | {enrolled: digest},
            "change outside enrolled host source")
    before = baseline[relative]
    if digest != before:
        target = original / relative
        data = (candidate / enrolled).read_bytes()
        validate_change(target.read_bytes(), data)
        target.write_bytes(data)
        require(sha256(target) == digest, "candidate changed during admission")
    return {"file": relative, "original": before, "candidate": digest}


def prepare(pool, work, session, identity, relative, before, after, *, fixture_roots):
    """Approve exactly the verified single-file edit before the sole writer runs."""
    original = _tree(work / "original")
    candidate = _tree(work / "candidate")
    require(relative.endswith(".py") and relative in original
            and original[relative] == before and before != after
            and candidate == original | {relative: after}, "unauthorized source change")
    return {
        "S0": {"verified": True, "file": relative, "original": before, "candidate": after},
        "S1": {"pruned": False, "device_seconds": 0},
        "build": register(pool, (work, session, *fixture_roots), identity),
    }


@dataclass
class Ledger:
    """Reconstruct valid token prefixes independently of scheduler counters."""

    case: dict
    batch: int = 0
    computed: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)
    completed: set = field(default_factory=set)
    preempted: set = field(default_factory=set)
    blocks: dict = field(default_factory=dict)
    cached: dict = field(default_factory=dict)
    resident: set = field(default_factory=set)
    coverage: set = field(default_factory=set)
    first: str | None = None
    initial: tuple | None = None

    def __post_init__(self):
        self.requests = self.case["requests"]
        self.outputs = {key: [] for key in self.requests}
        self.physical = self.case.get("physical", False)

    def _queue(self, event, occupied):
        _frame(event, "free_ids", "linked", "cached_ids")
        ids = _ids(event["free_ids"])
        require(type(event["linked"]) is bool, "missing queue links")
        if len(set(ids)) != len(ids):
            raise Violation("double_release")
        if not event["linked"]:
            raise Violation("free_queue_links")
        if set(ids) != self.initial[0] - occupied:
            raise Violation("free_queue_leak")
        cached = _ids(event["cached_ids"])
        if len(set(cached)) != len(cached) or not set(cached) <= self.initial[0]:
            raise Violation("invalid_cache_inventory")

    def _cache(self, event):
        resident = set(event["cached_ids"])
        if any(self.cached.get(block) is None for block in resident):
            raise Violation("stale_cache")
        self.resident = resident

    def _snapshot(self, event, active):
        """Count each physical block once for capacity and once per live owner for refs."""
        blocks = event["blocks"]
        require(isinstance(blocks, dict) and blocks.keys() == active, "incomplete block table")
        refs = Counter()
        for key, ids in blocks.items():
            for block in ids:
                if block not in self.initial[0]:
                    raise Violation("invalid_block", key)
                refs[str(block)] += 1
        if (content(dict(refs)) != content(event["refs"])
                or _integer(event["free"]) + len(refs) != self.case["capacity"]):
            raise Violation("block_accounting")
        if self.physical:
            self._queue(event, {int(block) for block in refs})
        return blocks

    def _ownership(self, event, starts, ends):
        size = self.case["block_size"]
        blocks = event["blocks"]
        owners = {}
        updates = {}
        for key, ids in blocks.items():
            start, end = starts.get(key), ends.get(key)
            tokens = self.requests[key]["prompt"] + self.outputs[key]
            if end is not None and (end > len(tokens) or len(ids) != (end + size - 1) // size):
                raise Violation("invalid_extent", key)
            old = self.blocks.get(key, [])
            if ids[:len(old)] != old:
                raise Violation("live_block_changed", key)
            for index, block in enumerate(ids):
                boundary = (index + 1) * size
                prefix = tokens[:boundary]
                write = start is not None and boundary > start and index * size < end
                if block in owners:
                    other, prior, writable = owners[block]
                    if write and block in ids[:index] and self.cached.get(block) is not None:
                        raise Violation("shared_prefix_write", key)
                    if other == key or prior != prefix or write or writable:
                        raise Violation("block_alias", key)
                    self.coverage.add("shared_prefix")
                if start is not None and boundary <= start:
                    hit = self.physical and key not in self.blocks
                    if self.cached.get(block) != prefix or (hit and block not in self.resident):
                        raise Violation("invalid_cached_prefix", key)
                    if hit:
                        self.coverage.add("prefix_hit")
                owners[block] = key, prefix, write
                if write:
                    if block in self.resident and self.cached[block] != prefix:
                        self.coverage.add("eviction")
                    updates[block] = prefix if boundary <= end else None
        self.cached.update(updates)

    def _rows(self, event):
        """Reconstruct the runner table from its initial rows and subsequent deltas."""
        _frame(event, "counts", "total", "admitted", "computed", "waiting", "preempted",
               "initial", "rows")
        _table(event, physical=self.physical)
        inventory = _inventory(event["initial"])
        if self.initial is None:
            require(len(inventory[0]) == inventory[2] == self.case["capacity"],
                    "unverified initial capacity")
            self.initial = inventory
            if self.physical:
                self._queue(event["initial"], set())
                self._cache(event["initial"])
        require(self.initial == inventory, "inventory changed")
        counts, rows = event["counts"], event["rows"]
        if self.case.get("allow_untriggered"):
            require(isinstance(counts, dict) and counts and isinstance(rows, dict)
                    and rows.keys() <= counts.keys(), "unverified runner table")
            require(isinstance(event["computed"], dict)
                    and event["computed"].keys() <= event["blocks"].keys(),
                    "unverified computed table")
        else:
            self._complete_rows(event)
        for field_name in ("waiting", "preempted", "admitted"):
            value = event[field_name]
            require(isinstance(value, list) and all(isinstance(k, str) for k in value),
                    "invalid request list")
        for key, row in rows.items():
            _frame(row, "start", "added")
            _integer(row["start"])
            _ids(row["added"])
            require(("resume" in row) == (key in self.preempted), "unverified resume")
            if key in self.preempted:
                _ids(row["resume"])
            if key in self.blocks or key in self.preempted:
                _frame(row, "cursor")
                _integer(row["cursor"])
            else:
                _frame(row, "prompt")
                _ids(row["prompt"])
        return rows

    @staticmethod
    def _complete_rows(event):
        counts, rows = event["counts"], event["rows"]
        require(isinstance(counts, dict) and counts and isinstance(rows, dict)
                and rows.keys() == counts.keys(), "missing runner rows")
        require(isinstance(event["computed"], dict)
                and event["computed"].keys() == event["blocks"].keys(), "missing computed count")

    def schedule(self, event):
        """Authorize only exact rows for the observed batch, including any late feedback."""
        self.batch += 1
        self._sequence(event, "schedule")
        rows = self._rows(event)
        counts = event["counts"]
        require(isinstance(counts, dict) and counts, "no scheduled work")
        if event["preempted"]:
            require(self.case["trigger"] == "resume", "preemption outside task")
            self.blocks = self.blocks.copy()
            for key in event["preempted"]:
                require(key in self.blocks and key not in counts, "unverified preemption")
                self.preempted.add(key)
                del self.blocks[key], self.computed[key]
        if (sum(_integer(n, 1) for n in counts.values()) != _integer(event["total"])
                or event["total"] > self.case["budget"]):
            raise Violation("batch_budget")
        live = self.requests.keys() - self.completed
        active = self.blocks.keys() | counts.keys()
        if not active <= live or len(active) > self.case["slots"]:
            raise Violation("invalid_membership")
        require(sorted(event["waiting"]) == sorted(live - active), "missing waiting request")
        require(event["blocks"].keys() == active, "missing active request")
        require(sorted(event["admitted"]) == sorted(active - self.blocks.keys() - self.preempted),
                "missing admission evidence")
        if self.batch == 1 and "first" in self.case:
            require(len(counts) == 1, "ambiguous first admission")
            self.first = next(iter(counts))
            if self.first != self.case["first"]:
                raise Violation("first_admission", self.first)
            self.coverage.add("order")

        starts, ends, feedback = {}, {}, {}
        for key in event["blocks"]:
            count = counts.get(key, 0)
            if key in event["computed"]:
                end = _integer(event["computed"][key])
                start = end - count
            elif key in self.computed or key in rows:
                start = self.computed[key] if key in self.computed else rows[key]["start"]
                end = start + count
            else:
                continue
            if key in rows:
                row = rows[key]
                if key in self.preempted:
                    if (row["resume"] != self.requests[key]["prompt"] + self.outputs[key]
                            or row["cursor"] != len(self.outputs[key])):
                        raise Violation("resume_mapping", key)
                    self.preempted.remove(key)
                    if self.outputs[key]:
                        self.coverage.add("resume")
                if (row["start"] != start
                        or self.blocks.get(key, []) + row["added"] != event["blocks"][key]
                        or (key in self.blocks and row["cursor"] != len(self.outputs[key]))
                        or (key not in self.blocks and "resume" not in row
                            and row["prompt"] != self.requests[key]["prompt"])):
                    raise Violation("runner_mapping", key)
            if key in self.computed:
                if start != self.computed[key]:
                    raise Violation("prefix_discontinuity", key)
            elif start < 0 or start % self.case["block_size"]:
                raise Violation("unaligned_prefix", key)
            starts[key], ends[key] = start, end
            if key not in counts:
                continue
            row = self.requests[key]
            cursor = len(self.outputs[key])
            target = len(row["prompt"]) + cursor
            if end < len(row["prompt"]) or (self.case["trigger"] == "resume" and end < target):
                self.coverage.add("chunk")
                feedback[key] = []
            elif end == target and cursor < len(row["tokens"]):
                feedback[key] = [row["tokens"][cursor]]
            else:
                raise Violation("invalid_cursor", key)
        self._ownership(event, starts, ends)
        self.blocks = self._snapshot(event, active)
        require(self.preempted.isdisjoint(counts), "unverified resume")
        require(ends.keys() == self.blocks.keys(), "unverified write extent")
        if self.physical:
            self._cache(event)
            prefill = {k for k in counts if starts[k] < len(self.requests[k]["prompt"])}
            if prefill and counts.keys() - prefill:
                self.coverage.add("mixed")
        if self.case.get("allow_untriggered"):
            self._complete_rows(event)
        self.computed.update(ends)
        return feedback

    def _sequence(self, event, stage):
        _frame(event, "case", "stage", "batch")
        require(event["case"] == self.case["id"] and event["stage"] == stage
                and _integer(event["batch"]) == self.batch, "out of order evidence")

    def _deliveries(self, event):
        _table(event, physical=self.physical)
        _frame(event, "states", "emitted", "outputs")
        for name in ("states", "outputs"):
            require(isinstance(event[name], dict) and event[name].keys() == self.requests.keys(),
                    "incomplete request evidence")
        for key, tokens in event["outputs"].items():
            _ids(tokens)
            require(isinstance(event["states"][key], str), "invalid request state")
        require(isinstance(event["emitted"], dict), "missing deliveries")
        for row in event["emitted"].values():
            require(isinstance(row, list) and len(row) == 2
                    and (row[1] is None or isinstance(row[1], str)), "invalid delivery")
            _ids(row[0])

    def _states(self, event):
        for key, state in event["states"].items():
            if key in self.completed:
                expected = "abort" if key == self.case.get("cancel") else "length"
            elif key in self.preempted:
                expected = "preempted"
            else:
                expected = "active" if key in self.blocks else "waiting"
            if state != expected:
                raise Violation("request_state", key)

    def accept(self, event, feedback):
        """Check both externally delivered tokens and the scheduler's retained cursor."""
        self._sequence(event, "output")
        self._deliveries(event)
        _frame(event, "cancel", "aborted", "confirmation")
        cancel = self.case.get("cancel") if self.batch == 1 else None
        require(event["cancel"] == cancel, "missing cancellation")
        require(event["aborted"] == ([cancel] if cancel else []), "unconfirmed cancellation")
        confirmation = event["confirmation"]
        if cancel:
            require(feedback.get(cancel), "no feedback in flight")
            _table(confirmation, physical=self.physical)
            _frame(confirmation, "state", "live")
            live = self.requests.keys() - self.completed - {cancel}
            require(confirmation["state"] == "abort" and confirmation["live"] == sorted(live),
                    "unconfirmed cancellation")
            retained = {k: v for k, v in self.blocks.items() if k != cancel}
            if self._snapshot(confirmation, retained.keys()) != retained:
                raise Violation("premature_release", cancel)
            if self.physical:
                self._cache(confirmation)
            self.coverage.add("cancel")
            self.completed.add(cancel)
        else:
            require(confirmation is None, "unexpected cancellation")
        expected = {}
        for key, tokens in feedback.items():
            if tokens and key != cancel:
                self.outputs[key].extend(tokens)
                finished = self.outputs[key] == self.requests[key]["tokens"]
                expected[key] = [tokens, "length" if finished else None]
                if finished:
                    self.completed.add(key)
        emitted = event["emitted"]
        cursors = event["outputs"]
        for key in self.requests:
            if (len(cursors[key]) > len(self.outputs[key])
                    or (key in emitted and key not in expected and emitted[key][0])):
                if key == cancel:
                    raise Violation("output_after_cancel", key)
                if key in feedback and not feedback[key]:
                    raise Violation("early_output", key)
            if cursors[key] != self.outputs[key]:
                raise Violation("output_cursor", key)
        self._states(event)
        if content(emitted) != content(expected):
            raise Violation("delivery_mismatch")
        remaining = self.blocks.keys() - self.completed
        released = {b for k in self.blocks.keys() - remaining for b in self.blocks[k]}
        retained = {b for k in remaining for b in self.blocks[k]}
        for key in sorted(remaining):
            for block in released.intersection(self.blocks[key]):
                if (str(block) not in event["refs"]
                        and event["free"] > self.case["capacity"] - len(retained)):
                    raise Violation("active_block_reclaimed", key)
                self.coverage.add("shared_release")
        current = self._snapshot(event, remaining)
        if self.physical:
            self._cache(event)
        if current != {key: self.blocks[key] for key in remaining}:
            raise Violation("premature_release")
        self.blocks = current

    def finish(self, event):
        self._sequence(event, "drained")
        self._deliveries(event)
        _frame(event, "live", "pending", "reset", "restored")
        restored = _inventory(event["restored"])
        require(type(event["reset"]) is bool, "missing reset result")
        require(self.batch > 0 and self.completed == self.requests.keys(), "not drained")
        require(event["live"] == [] and event["pending"] is False and not self.blocks,
                "outstanding requests")
        self._snapshot(event, set())
        self._states(event)
        if event["emitted"] or event["outputs"] != self.outputs:
            raise Violation("drain_output")
        if not event["reset"] or restored != self.initial:
            raise Violation("cache_not_restored")
        if self.physical:
            self._cache(event)
            self._queue(event["restored"], set())
            if event["restored"]["cached_ids"]:
                raise Violation("cache_not_restored")


def _task(case):
    """Withhold the reference tape, cancellation schedule and expected outcome."""
    fields = ("id", "policy", "slots", "budget", "block_size", "capacity", "seed", "max_steps")
    job = {k: case[k] for k in fields}
    job["requests"] = {
        k: {"prompt": v["prompt"], "priority": v["priority"], "arrival_time": v["arrival_time"],
            "limit": len(v["tokens"])}
        for k, v in case["requests"].items()
    }
    return job


def check(channel, cases, expected, *, coverage_deadline=None):
    """Keep the transcript with the verdict. A truncated worker cannot certify a failure."""
    def check_budget():
        if coverage_deadline is not None and time.monotonic() >= coverage_deadline:
            raise MissingEvidence("stage_timeout")

    loaded = channel.receive()
    require(content(loaded) == content(expected), "unverified loaded source")
    results = []
    for case in cases:
        ledger = Ledger(case)
        channel.send(_task(case))
        trace = []
        result = {"case": case["id"], "trace": trace}
        results.append(result)
        try:
            for _ in range(case["max_steps"] + 1):
                event = channel.receive()
                trace.append(event)
                if event.get("stage") == "drained":
                    ledger.finish(event)
                    check_budget()
                    result["drained"] = True
                    require(case["trigger"] in ledger.coverage, "trigger not exercised")
                    result["verdict"] = "PASS"
                    break
                feedback = ledger.schedule(event)
                check_budget()
                command = {
                    "tokens": feedback, "cancel": case.get("cancel") if ledger.batch == 1 else None,
                }
                trace.append({"feedback": command})
                channel.send(command)
                reply = channel.receive()
                trace.append(reply)
                ledger.accept(reply, feedback)
                check_budget()
                if (case.get("allow_untriggered") and ledger.batch == case["max_steps"]
                        and ledger.completed != ledger.requests.keys()):
                    raise MissingEvidence("batch limit exceeded")
                channel.send(True)
            else:
                raise MissingEvidence("batch limit exceeded")
        except Violation as error:
            if event.get("stage") != "drained":
                channel.send(None)
            result.update(verdict="FAIL", reason=str(error), request=error.request,
                          batch=ledger.batch)
            break
        except MissingEvidence as error:
            if event.get("stage") != "drained":
                channel.send(None)
            result.update(verdict="INCONCLUSIVE", reason=str(error))
            if case.get("allow_untriggered") and result.get("drained"):
                continue
            break
        finally:
            result.update(first=ledger.first, coverage=sorted(ledger.coverage))
    return {"loaded": loaded, "cases": results}
