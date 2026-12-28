"""Reconstruct homogeneous, closed-loop S4 windows from the physical request ledger."""

from decimal import Decimal
from pathlib import Path
from statistics import mean, median

from ..records import service_io
from . import _s4_matrix as matrix
from . import _s4_precision as precision

KINDS = ("S", "M", "P", "X", "D", "H1", "H2")
CASES = matrix.matrix("mixed")
BY_KIND = {k: [r for r in CASES if r.kind == k] for k in KINDS}
FORMAL = "s4-measurement.json"
DIAGNOSTIC = "s4-diagnostic.json"


def options(settings):
    sampling = settings["sampling"]
    if "isolated_mixed" not in sampling:
        return None
    cfg = sampling["isolated_mixed"]
    native = sampling.get("s4", {})
    profile = sampling.get("request_profile", native.get("profile"))
    if not native and "request_profile" not in sampling and sampling.get("s4_mode") == "task":
        profile = "mixed"
    if (not isinstance(cfg, dict)
            or cfg.keys() - {"concurrency", "window_requests", "profile_after_failures"}
            or profile != "mixed"
            or not sampling.get("adaptive") or native.get("interval_ms", 0) != 0):
        raise ValueError("Expected an adaptive, closed-loop mixed S4 profile")
    c = cfg.get("concurrency", native.get("concurrency", 4))
    if type(c) is not int or not 2 <= c <= 32 or native.get("concurrency", c) != c:
        raise ValueError("Declare matching mixed concurrency in [2, 32]")
    size = cfg.get("window_requests", max(6, 2 * c))
    after = cfg.get("profile_after_failures", 3)
    if type(size) is not int or not max(6, c) <= size <= 128:
        raise ValueError("Invalid isolated mixed window size")
    if type(after) is not int or after < 1:
        raise ValueError("Expected a positive profile_after_failures")
    primary = next(obj for obj in settings["objectives"] if obj["id"] == settings["ranking"][0])
    if primary["key"] != matrix.GEOMEAN_RATE or len(settings["objectives"]) != 1:
        raise ValueError("Isolated mixed requires the balanced E2E rate objective")
    if (len(settings["scenarios"]) != 1 or settings["scenarios"][0]["requests"] != len(CASES)
            or settings["scenarios"][0]["required_successes"] != len(CASES)):
        raise ValueError("Isolated mixed requires all 32 logical requests")
    matrix.validate_rate(settings, primary)
    matrix.validate_bucket_limits(primary, "mixed")
    return {"concurrency": c, "window_requests": size, "profile_after_failures": after,
            "limits": primary["bucket_regression_pct"], "objective": primary["id"],
            "scenario": settings["scenarios"][0]}


def task_context(root, directory, settings, attempt, binding, number):
    """Plain task has its own quality command and never receives a private sample."""
    protocol = service_io.safe_path(root, attempt.get("protocol_path", "frozen/protocol"))
    ledger = service_io.safe_path(directory, f"execution/measure-{number:03d}/load.json")
    return {"binding": binding, "repetition": number, "isolated_mixed": options(settings),
            "ledger": str(ledger), "inputs": str(protocol), "selected": [], "top_k": 0}


def verify_task(scope, doc, ids):
    ledger = service_io.read(Path(scope["ledger"]))
    if any("sample" in row for row in ledger["requests"]) or not service_io.same_json(
        doc, result(scope, ledger, ids),
    ):
        raise ValueError("Inconsistent isolated task load")


def capacity(config):
    # Reserve room for warmup, stragglers and drain guards. Never drop evidence on overflow.
    return 3 * config["window_requests"] + 16 * config["concurrency"]


def corpus(protocol, name, config):
    tokens = service_io.read(service_io.safe_path(protocol, name))["tokens"]
    if (not isinstance(tokens, list) or len(tokens) < 16384 + len(KINDS) * capacity(config)
            or any(type(t) is not int or t < 0 for t in tokens)):
        raise ValueError("Incomplete tokenized S4 corpus")
    return tuple(tokens)


def inputs(tokens, config, kind):
    case = BY_KIND[kind][0]
    start = KINDS.index(kind) * capacity(config)
    prefix = tokens[start:start + case.prefix_tokens] if kind == "P" else ()
    return prefix, start + len(prefix)


def validate_inputs(settings, protocol):
    config = options(settings)
    if not config:
        return
    leading, suffixes = set(), set()
    for name in (FORMAL, DIAGNOSTIC):
        tokens = corpus(protocol, name, config)
        for kind in KINDS:
            prefix, offset = inputs(tokens, config, kind)
            if prefix:
                if prefix[:16] in leading:
                    raise ValueError("Repeated S4 priming prefix")
                leading.add(prefix[:16])
            seen = suffixes if prefix else leading
            for i in range(offset, offset + capacity(config)):
                key = tokens[i:i + 16]
                if key in seen:
                    raise ValueError("Repeated S4 input prefix within or across corpora")
                seen.add(key)


def extra(window_ms, limit):
    a, b = (Decimal(str(t)) for t in window_ms)
    return 200 * abs(a - b) > Decimal(str(limit)) * (a + b)


class Stream:
    """Assign by dispatch order. The last outstanding score never runs in a draining queue."""

    def __init__(self, config, kind):
        self.size = config["window_requests"]
        self.limit = config["limits"][kind]
        self.cases = BY_KIND[kind]
        self.capacity = capacity(config)
        self.next_guard = 3 * self.size
        self.cold = set(range(config["concurrency"]))
        self.issued = 0
        self.times = []
        self.means = []
        self.done = False

    def issue(self):
        if self.done:
            raise ValueError("Dispatch after isolated drain")
        if self.cold or self.issued == self.size:
            slot = self.next_guard
            if slot == self.capacity:
                raise ValueError("Isolated guard budget exhausted")
            self.next_guard += 1
            return 0, None, slot
        window = len(self.means) + 1
        slot = (window - 1) * self.size + self.issued
        index = 2 * self.issued + window - 1
        self.issued += 1
        ordinal = self.cases[index].ordinal if window <= 2 and index < len(self.cases) else None
        return window, ordinal, slot

    def finish(self, lane, window, elapsed):
        self.cold.discard(lane)
        if not window:
            return
        self.times.append(elapsed)
        if len(self.times) == self.size:
            self.means.append(mean(self.times))
            self.times.clear()
            self.issued = 0
            self.done = window == 3 or (window == 2 and not extra(self.means, self.limit))


def _stream(config, segment, top_k, last, logical, all_rows):
    kind = segment["kind"]
    state = Stream(config, kind)
    rows = segment["rows"]
    c = config["concurrency"]
    if (segment["reset"] is not True or type(segment["primed_tokens"]) is not int
            or segment["primed_tokens"] != (1024 if kind == "P" else 0)
            or not c <= len(rows) <= capacity(config)):
        raise ValueError("Missing isolated cache boundary or invalid stream length")
    if kind == "P":
        all_rows.append(segment["prime"])
    active = {}
    count = 0

    def dispatch(lane, previous=None):
        nonlocal count
        if count >= len(rows):
            raise ValueError("Missing continuous S4 load")
        row = rows[count]
        count += 1
        window, ordinal, _ = state.issue()
        # Tail guards can complete after their last decode peer has drained.
        matrix.check_execution(state.cases[0], row, top_k, scored=bool(window))
        if (row["cached_tokens"] != segment["primed_tokens"]
                or not service_io.same_json([row["lane"], row["window"], row["ordinal"]],
                                            [lane, window, ordinal])
                or not service_io.finite_number(row["reserved"])
                or not service_io.finite_number(row["released"])
                or not last <= row["reserved"] <= row["start"] < row["end"] <= row["released"]
                or previous is not None and row["reserved"] != previous):
            raise ValueError("Invalid isolated dispatch or cache evidence")
        if ordinal:
            logical[ordinal] = row
        active[lane] = row
        all_rows.append(row)

    for lane in range(c):
        dispatch(lane)
    if len({r["reserved"] for r in active.values()}) != 1:
        raise ValueError("Incomplete initial S4 fill")
    for index in range(len(rows)):
        lane = min(active, key=lambda i: (active[i]["released"], active[i]["completion"]))
        row = active.pop(lane)
        if type(row["completion"]) is not int or row["completion"] != index:
            raise ValueError("Invalid isolated completion order")
        state.finish(lane, row["window"], row["end"] - row["start"])
        if not state.done:
            dispatch(lane, row["released"])
    if active or count != len(rows) or not state.done:
        raise ValueError("Incomplete or trailing S4 stream")
    if kind == "D":
        _check_overlap(rows)
    return {"e2e": median(state.means), "windows_ms": state.means}, row["released"]


def _check_overlap(rows):
    # Workers may start out of reservation order. Only actual sends can overlap.
    ordered = sorted(rows, key=lambda r: r["start"])
    prior_end = 0
    for i, row in enumerate(ordered):
        if row["window"] and prior_end <= row["start"] and (
            i + 1 == len(ordered) or ordered[i + 1]["start"] >= row["last"]
        ):
            raise ValueError("Missing isolated concurrent decode")
        prior_end = max(prior_end, row["last"])


def result(scope, ledger, ids):
    """Verify physical identities and recompute every window, including the optional third."""
    config = scope["isolated_mixed"]
    native = "config" in scope
    top_k = scope["config"]["top_k"] if native else scope["top_k"]
    segments = ledger["streams"]
    if (not service_io.same_json(ledger["binding"], scope["binding"])
            or not service_io.same_json(ledger["repetition"], scope["repetition"])
            or [s["kind"] for s in segments] != list(KINDS)):
        raise ValueError("Unbound or reordered S4 streams")
    logical, rows, metrics, last = {}, [], {}, 0
    for segment in segments:
        metrics[segment["kind"]], last = _stream(config, segment, top_k, last, logical, rows)
    for row in rows:
        key = row["request_id"]
        if (not isinstance(key, str) or not key.strip() or key in ids
                or ("box_request" in row and row["box_request"]["request_id"] != key)):
            raise ValueError("Reused isolated request")
        ids.add(key)
    samples = ledger["rows" if native else "requests"]
    for case, sample in zip(CASES, samples, strict=True):
        if (type(sample["id" if native else "ordinal"]) is not int
                or sample["request_id"] != logical[case.ordinal]["request_id"]
                or sample["id" if native else "ordinal"] != case.ordinal):
            raise ValueError("Unbound isolated logical request")
    scenario = config["scenario"]
    values = {**metrics, "requests": len(CASES), "successes": len(CASES),
              "workload": scenario["workload"], "units": {config["objective"]: "1/s"},
              matrix.GEOMEAN_RATE: matrix.geomean_rate({k: v["e2e"] for k, v in metrics.items()})}
    document = {"status": "completed", "binding": scope["binding"],
                "physical_requests": len(rows), "scenarios": {scenario["id"]: values}}
    if any("box_request" in r for r in rows):
        document["box_requests"] = [r["box_request"] for r in rows]
    if native:
        document["s4"] = _quality(scope, ledger, rows, last)
    else:
        document["request_ids"] = [r["request_id"] for r in samples]
    return document


def _quality(scope, ledger, physical, last):
    config = scope["config"]
    selected = ledger["selected"]
    matrix.check_selection(CASES, selected)
    reference = scope["reference"]
    if reference is not None and sorted(map(int, reference)) != selected:
        raise ValueError("Changed isolated S4 sample selection")
    comparisons = {}
    for case, row in zip(CASES, ledger["rows"], strict=True):
        if (case.ordinal in selected) != ("sample" in row):
            raise ValueError("Invalid isolated sample retention")
        if "sample" in row:
            sample = row["sample"]
            if len(sample) != case.output_tokens:
                raise ValueError("Incomplete isolated sample")
            base = reference[str(case.ordinal)] if reference else sample
            comparisons[case.ordinal] = precision.compare(
                config, sample, None if scope.get("calibration") else base,
                binding=scope["binding_quality"],
            )
    errors = []
    for row in physical:
        if "probability_error" in row:
            sampled = row.get("ordinal") in selected
            precision.check_error(row, sampled, config, scope["binding_quality"])
            errors.append(row["probability_error"])
    score = precision.score(config, CASES, selected, comparisons, complete=True,
                            binding=scope["binding_quality"], unsampled_errors=errors)
    remaining = scope["repetitions"] - scope["repetition"]
    interrupted = bool(scope["enforce"] and score["violations"] and remaining)
    return {**score, "complete": True, "interrupted": interrupted, "groups": [],
            "requests": len(CASES), "repetition": scope["repetition"],
            "trigger": {"reason": "precision", "time_ms": last} if interrupted else None,
            "omitted_repetitions": remaining if interrupted else 0, "drained_ms": last}
