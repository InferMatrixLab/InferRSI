"""Replayable, request-indexed S4 decisions for a single service measurement."""

from collections import Counter, defaultdict
from math import fsum
from pathlib import Path
from statistics import mean, median

from ..records import service_io
from . import _s4_matrix as matrix
from . import _s4_precision as precision
from . import median_ci, mixed
from .service import (
    service_assessment,
    service_client_completed,
    service_measurement_metric,
    service_metric_change,
)

BASELINE_RULE = "paired-service/v1"


def request_level(sampling):
    """Both clients with private output samples require isolation and exact Box counts."""
    return "s4" in sampling or "request_profile" in sampling


def request_count(sampling, document):
    if "request_profile" in sampling:
        ids = document.get("request_ids")
        return len(ids) if isinstance(ids, list) else None
    summary = document.get("s4")
    return summary.get("requests") if isinstance(summary, dict) else None


def mode(settings, level, *, new_campaign=False):
    """Select the terminal service stage from the frozen screening level."""
    sampling = settings["sampling"]
    configured = "s4" in sampling
    if level != "multistage":
        if request_level(sampling) or "mixed_review" in sampling:
            raise ValueError("S4 requires --multistage")
        return None
    if new_campaign:
        if "mixed_review" in sampling:
            raise ValueError("New multistage sessions do not accept sampling.mixed_review")
        task = settings.get("verify_cold_operator") is True
        selected = sampling.get("s4_mode", "task" if task else "matrix")
        if selected == "matrix" and not configured:
            raise ValueError("Multistage requires a sampling.s4 matrix or explicit "
                             "sampling.s4_mode='task' for a task-owned workload")
        if (selected not in ("matrix", "task") or (selected == "task" and configured)
                or (selected == "matrix" and "request_profile" in sampling)):
            raise ValueError("Incompatible sampling.s4_mode and S4 matrix")
        if "kl_limits" in sampling:
            if "request_profile" not in sampling:
                raise ValueError("Task KL limits require sampling.request_profile")
            mixed.validate_kl_limits(sampling["kl_limits"])
        if selected == "task" and "request_profile" not in sampling and any(
            "bucket_regression_pct" in obj for obj in settings["objectives"]
        ):
            raise ValueError("Task bucket limits require sampling.request_profile")
        if ("request_profile" in sampling or sampling.get("s4", {}).get("top_k")) and (
            sampling["baseline"]["repetitions"] < 2
        ):
            raise ValueError("Top-5 calibration needs at least two baseline waves")
    return "matrix" if configured else "task"


def sampling_policy(plan, role, stage_id=None):
    if "baseline_rule" in plan and plan["baseline_rule"] != BASELINE_RULE:
        raise ValueError("Unknown multistage sampling protocol")
    policy = matrix.frozen_policy(plan, stage_id)
    if not policy or policy["sampling"] == "fixed":
        return None
    return {
        "ci_half_width_pct": policy["ci_half_width_pct"],
        "max_pilots": plan["evaluation_settings"]["sampling"][role]["repetitions"],
        **({"minimum_waves": policy["minimum_waves"]} if "minimum_waves" in policy else {}),
    }


def controlled(attempt, execution):
    """Only standalone and audited hot rounds can acknowledge a partial workload."""
    return ("stage_id" not in attempt and (
        "box" not in execution or execution.get("evaluation_path") == "box"
    ))


def private_directory(root, directory):
    relative = directory.relative_to(root).as_posix()
    return service_io.safe_path(root, f".private/s4/{relative}/execution")


def stop_assessment(summary):
    """Only a confirmed precision violation can settle an interrupted matrix."""
    if not summary["violations"] or (summary.get("trigger") or {}).get("reason") != "precision":
        raise ValueError("Missing S4 precision violation for early stop")
    return service_assessment("FAIL", "s4_early_stop", quality_passed=False)


def exhausted(settings, binding, docs, policy):
    if len(docs) != policy["max_pilots"]:
        raise ValueError("Adaptive measurement stopped before exhausting its budget")
    if "s4" in settings["sampling"] and matrix.builtin(settings):
        quality = quality_result(settings, binding, docs)
        if quality["violations"]:
            return service_assessment(
                "FAIL", "quality_gate_not_met", performance=None, quality_passed=False,
            ), quality
    return service_assessment(
        "INCONCLUSIVE", "median_ci", performance=None, quality_passed=None,
    ), None


def context(
    root, directory, settings, attempt, binding, previous, *, controlled, final_baseline=None,
    calibration=False,
):
    """Anchor precision to the initial run and performance to the comparison parent."""
    config = settings["sampling"]["s4"]
    number = len(previous) + 1
    initial = final_baseline or attempt.get("initial")
    reference = None
    anchor_binding = initial["binding"] if initial else binding
    if initial or number > 1:
        source = service_io.safe_path(root, initial["path"]).parent if initial else directory
        private = private_directory(root, source)
        anchor = service_io.read(service_io.safe_path(private, "measure-001/s4.json"))
        reference = {str(r["id"]): r["sample"] for r in anchor["rows"] if "sample" in r}
        if (
            anchor["binding"] != anchor_binding
            or anchor["protocol"] != settings["protocol_id"]
            or anchor["repetition"] != 1
            or anchor["config"] != config
            or sorted(int(i) for i in reference) != anchor["selected"]
            or sorted(row["id"] for row in anchor["rows"])
            != list(range(1, settings["scenarios"][0]["requests"] + 1))
        ):
            raise ValueError("Incompatible S4 precision reference")
    elif attempt["role"] != "baseline":
        raise ValueError("Missing S4 initial reference")
    parent = attempt.get("parent")
    candidate = attempt["role"] == "candidate" and attempt.get("kind") == "round"
    return {
        "ledger": str(service_io.safe_path(
            private_directory(root, directory), f"measure-{number:03d}/s4.json"
        )),
        "binding": binding,
        "protocol": settings["protocol_id"],
        "config": config,
        "repetition": number,
        "scenario": settings["scenarios"][0],
        "objectives": settings["objectives"],
        "ranking": settings["ranking"],
        "reference": reference,
        "anchor": anchor_binding,
        "parent": parent["measurements"] if parent else None,
        "previous": [doc["scenarios"][settings["scenarios"][0]["id"]] for doc in previous],
        "repetitions": settings["sampling"][attempt["role"]]["repetitions"],
        "candidate": candidate,
        "binding_quality": matrix.builtin(settings),
        "calibration": calibration,
        "enforce": (
            controlled and candidate and matrix.builtin(settings) and config["stop"] == "enforce"
        ),
    }


def _metrics(row):
    return {
        "e2e": row["end"] - row["start"],
        "ttft": row["first"] - row["start"],
        "tpot": (row["last"] - row["first"]) / (row["output_tokens"] - 1),
    }


def _check_execution(request, row, top_k):
    times = [row[k] for k in ("start", "first", "last", "end")]
    if not all(service_io.finite_number(t) and t >= 0 for t in times) or times != sorted(times):
        raise ValueError("Invalid S4 timing")
    if any(
        type(row[k]) is not int or row[k] != expected
        for k, expected in (
            ("input_tokens", request.input_tokens),
            ("output_tokens", request.output_tokens),
            ("top_k", top_k),
        )
    ):
        raise ValueError("Incompatible S4 work or probability settings")
    kind = request.kind
    for key in ("cached_tokens", "media_tokens", "chunks", "overlap_steps", "kv_tokens"):
        if key in row and (type(row[key]) is not int or row[key] < 0):
            raise ValueError("Invalid S4 execution evidence")
    if kind in ("M", "P"):
        required = request.prefix_tokens if kind == "P" else 0
        if row.get("cached_tokens") != required:
            raise ValueError("Unverified S4 prefix reuse")
    if request.media:
        if (
            row.get("media") != request.media
            or any(type(v) is not int for v in row["media"].values())
            or row.get("media_tokens", 0) <= 0
            or type(row.get("media_owner")) is not int
            or row.get("media_owner") != request.ordinal
        ):
            raise ValueError("Unverified S4 media consumption")
    elif kind == "X" and row.get("chunks", 0) < 2:
        raise ValueError("Missing S4 chunk boundary")
    elif kind == "D" and not 4 <= row.get("overlap_steps", 0) <= request.output_tokens:
        raise ValueError("Missing S4 concurrent decode")
    elif kind.startswith("H") and row.get("kv_tokens", 0) < request.input_tokens:
        raise ValueError("Missing S4 long-context evidence")


def arrival(config, index):
    """Schedule open-loop arrivals independently of receipt order and stop checks."""
    interval = config["interval_ms"]
    burst = config["burst_gap_ms"]
    if config["profile"] == "media":
        if index < 12:
            return index * interval
        batch, offset = divmod(index - 12, 3)
        return (12 + 3 * batch) * interval + offset * burst
    return index * interval if index < 24 else 24 * interval + (index - 24) * burst


class Measurement:
    """Use the same reducer for online decisions, stage validation and settlement."""

    def __init__(self, scope, selected):
        self.scope = scope
        self.config = scope["config"]
        self.requests = matrix.matrix(self.config["profile"])
        matrix.check_selection(self.requests, selected)
        reference = scope["reference"]
        if reference is not None:
            if set(reference) != {str(i) for i in selected} or any(
                len(reference[str(i)]) != self.requests[i - 1].output_tokens for i in selected
            ):
                raise ValueError("S4 selection changed or the reference is incomplete")
        self.selected = selected
        self.rows = {}
        self.request_ids = set()
        self.comparisons = {}
        self.prefix = 0
        self.groups = []
        self.performance_observation = None
        self.trigger = None
        self.signal = None
        self.stopped_ms = None
        self.duration = len(self.requests) * self.config["interval_ms"]

    def _slo(self, row):
        values = _metrics(row)
        return all(values[k] <= v for k, v in self.config["slo_ms"].items())

    def _performance(self, boundary, now, starts):
        scope, parent = self.scope, self.scope["parent"]
        obj = next(o for o in scope["objectives"] if o["id"] == scope["ranking"][0])
        key = "e2e" if obj["key"] == matrix.GEOMEAN_RATE else obj["key"]
        if (
            not scope["candidate"]
            or self.config["phase"] != "A"
            or not parent
            or not obj["gain"]
            or key not in ("e2e", "goodput")
            or not parent.get("s4_groups")
        ):
            return
        refs = parent["s4_groups"]
        for i in range(len(self.groups) - 3, len(self.groups)):
            base, observed = refs[i][key], self.groups[i][key]
            threshold = self.config["regression_pct"] + self.config["noise_pct"][i]
            loss = observed - base if key == "e2e" else base - observed
            if base <= 0 or 100 * loss <= threshold * base:
                return
        if obj["key"] == matrix.GEOMEAN_RATE:
            # Unseen workloads have no positive latency floor, so a finite upper
            # bound on their speedup is unavailable. Observe only unavoidable
            # breaches of a workload's own latency cap.
            bounds = {}
            reduce = mean if obj["aggregate"] == "mean" else median
            for kind, limit in obj["bucket_regression_pct"].items():
                ids = [r.ordinal for r in self.requests if r.kind == kind]
                current = fsum(_metrics(self.rows[i])["e2e"] for i in ids if i in self.rows)
                values = [s[kind]["e2e"] for s in scope["previous"]] + [current / len(ids)]
                best = reduce(values + [0] * (scope["repetitions"] - len(values)))
                base = parent["s4_e2e_ms"][kind]
                if 100 * (best - base) > limit * base:
                    bounds[f"{kind}.e2e"] = best
            if bounds:
                self.performance_observation = self._event(
                    now, starts, reason="performance", boundary=boundary, bounds=bounds,
                )
            return
        bounds = {}
        for goal in scope["objectives"]:
            if not goal["gain"]:
                continue
            metric = goal["key"]
            if metric == "e2e":
                # Online insertion follows dispatch, replay insertion follows completion.
                total = fsum(
                    self.rows[i]["end"] - start if i in self.rows else now - start
                    for i, start in starts.items()
                )
                current, best = total / len(self.requests), 0
            elif metric == "goodput" and self.duration > 0:
                possible = len(self.requests) - sum(not self._slo(r) for r in self.rows.values())
                current = 1000 * possible / max(now, self.duration)
                best = 1000 * len(self.requests) / self.duration
            else:
                return
            values = [s[metric] for s in scope["previous"]] + [current]
            values += [best] * (scope["repetitions"] - len(values))
            optimistic = (mean if goal["aggregate"] == "mean" else median)(values)
            baseline = parent["values"][goal["id"]]
            if baseline <= 0:
                return
            change = service_metric_change(goal, optimistic, baseline)
            if change >= goal["gain_threshold"]:
                return
            bounds[goal["id"]] = optimistic
        # A bound is diagnostic even in enforce mode. It must never consume the
        # precision trigger or change the set of requests used for formal scoring.
        self.performance_observation = self._event(
            now, starts, reason="performance", boundary=boundary, bounds=bounds,
        )

    def _event(self, now, starts, **reason):
        return {
            **reason,
            "time_ms": now,
            "completed": len(self.rows),
            "in_flight": sorted(starts.keys() - self.rows.keys()),
        }

    def signal_point(self, index, sample, now, starts):
        """Check an irrevocable point failure before the stream reaches its terminal row."""
        if (
            self.trigger
            or not self.scope["candidate"]
            or not self.scope["binding_quality"]
            or index not in self.selected
        ):
            return
        reference = self.scope["reference"][str(index)]
        aligned = all(a[0] == b[0] for a, b in zip(sample[:-1], reference))
        base = reference[len(sample) - 1] if aligned else None
        check = precision.point(self.config, sample[-1], base)
        if check.violations or (
            base and sample[-1][0] != base[0] and not self.config["max_divergences"]
        ):
            self.signal = {"id": index, "position": len(sample), "after": len(self.rows), "ms": now}
            self.trigger = self._event(now, starts, reason="precision", position=len(sample))

    def _score(self, complete):
        return precision.score(
            self.config,
            self.requests,
            self.selected,
            self.comparisons,
            complete=complete,
            binding=self.scope["binding_quality"],
            unsampled_errors=[
                r["probability_error"] for r in self.rows.values() if "probability_error" in r
            ],
        )

    def finish(self, row, starts):
        index = row["id"]
        if type(index) is int and index in self.rows and self.rows[index] == row:
            return
        if (
            type(index) is not int
            or index in self.rows
            or not 1 <= index <= len(self.requests)
            or index not in starts
            or starts[index] != row["start"]
        ):
            raise ValueError("Invalid S4 request identity")
        request = self.requests[index - 1]
        physical = row["request_id"]
        if (
            not isinstance(physical, str)
            or not physical.strip()
            or physical in self.request_ids
            or ("box_request" in row and row["box_request"]["request_id"] != physical)
        ):
            raise ValueError("Invalid or reused S4 physical request")
        _check_execution(request, row, self.config["top_k"])
        if self.config["interval_ms"]:
            lag = row["start"] - arrival(self.config, index - 1)
            if not 0 <= lag <= self.config["max_lag_ms"]:
                raise ValueError("Invalid S4 arrival time")
        if (index in self.selected) != ("sample" in row):
            raise ValueError("Invalid S4 sample retention")
        if "probability_error" in row and (
            "sample" in row
            or not self.config["top_k"]
            or row["probability_error"] not in ("invalid", "nonfinite")
            or (row["probability_error"] == "invalid" and self.scope["binding_quality"])
        ):
            raise ValueError("Invalid S4 probability diagnostic")
        if "sample" in row:
            sample = row["sample"]
            if len(sample) != request.output_tokens:
                raise ValueError("Incomplete S4 sample")
            reference = self.scope["reference"]
            base = reference[str(index)] if reference else sample
            self.comparisons[index] = precision.compare(
                self.config,
                sample,
                None if self.scope.get("calibration") else base,
                binding=self.scope["binding_quality"],
            )
        self.request_ids.add(physical)
        self.rows[index] = row
        if (
            self.trigger is None
            and self.scope["candidate"]
            and self.scope["binding_quality"]
            and ("sample" in row or "probability_error" in row)
            and self._score(False)["violations"]
        ):
            self.trigger = self._event(row["end"], starts, reason="precision")
        # A fast later response cannot replace a missing member of a planned cohort.
        while self.prefix + 1 in self.rows:
            self.prefix += 1
            if len(self.requests) == 32 and self.prefix in (4, 8, 12, 16):
                group = [self.rows[i] for i in range(self.prefix - 3, self.prefix + 1)]
                metrics = {"e2e": mean(_metrics(r)["e2e"] for r in group)}
                if self.config["slo_ms"]:
                    metrics["goodput"] = sum(self._slo(r) for r in group)
                self.groups.append(metrics)
                if self.performance_observation is None and self.prefix >= 12:
                    self._performance(self.prefix, row["end"], starts)

    def _check_dispatch(self):
        """Check dispatch order and capacity independently of the terminal receipt order."""
        if self.trigger and self.scope["enforce"]:
            if (
                not service_io.finite_number(self.stopped_ms)
                or self.stopped_ms < self.trigger["time_ms"]
            ):
                raise ValueError("Missing S4 stop acknowledgement")
        elif self.stopped_ms is not None:
            raise ValueError("Unexpected S4 stop acknowledgement")

        limit = self.config.get("concurrency", len(self.requests))
        active = []
        previous = -1
        for index in range(1, len(self.rows) + 1):
            row = self.rows.get(index)
            if row is None or row["start"] < previous:
                raise ValueError("Invalid S4 dispatch order")
            previous = row["start"]
            if self.stopped_ms is not None and previous > self.stopped_ms:
                raise ValueError("S4 dispatch after stop acknowledgement")
            active = [end for end in active if end > previous]
            if len(active) >= limit:
                raise ValueError("Exceeded S4 concurrency")
            active.append(row["end"])
            # Decode must occur between dispatch and receipt of the last token.
            # Device telemetry remains responsible for the actual overlap count.
            if self.requests[index - 1].kind == "D" and not any(
                peer is not row
                and max(row["start"], peer["start"]) < min(row["last"], peer["last"])
                for peer in self.rows.values()
            ):
                raise ValueError("No concurrent S4 decode peer")

    def result(self):
        complete = self.prefix == len(self.requests)
        remaining = self.scope["repetitions"] - self.scope["repetition"]
        interrupted = bool(self.scope["enforce"] and self.trigger and (not complete or remaining))
        if not complete and not (self.rows and interrupted):
            raise ValueError("Incomplete S4 matrix")
        self._check_dispatch()
        score = self._score(complete and not interrupted)
        cohorts = defaultdict(list)
        for request in self.requests:
            cohorts[request.group].append(request.ordinal)
        coverage = [
            {
                "planned": len(ids),
                "received": sum(i in self.rows for i in ids),
                "selected": sum(i in self.selected for i in ids),
                "retained": sum(i in self.comparisons for i in ids),
            }
            for ids in cohorts.values()
        ]
        summary = {
            **score,
            "coverage": coverage,
            "groups": self.groups,
            "performance_observation": self.performance_observation,
            "trigger": self.trigger,
            "prefix": self.prefix,
            "requests": len(self.rows),
            "complete": complete,
            "interrupted": interrupted,
            "stopped_ms": self.stopped_ms,
            "omitted_repetitions": remaining if interrupted else 0,
            "repetition": self.scope["repetition"],
            "unsent": list(range(len(self.rows) + 1, len(self.requests) + 1)),
            "drained_ms": max(r["end"] for r in self.rows.values()),
        }
        document = {"binding": self.scope["binding"], "s4": summary, "status": "completed"}
        rows = list(self.rows.values())
        if any("box_request" in r for r in rows):
            document["box_requests"] = [r["box_request"] for r in rows]
        duration = max(self.duration, summary["drained_ms"])
        if duration <= 0:
            raise ValueError("Missing S4 elapsed time")

        # A partial trial still has to admit a valid result after all in-flight
        # work drains. Give unsent requests zero latency and full useful work.
        def averages(items, planned):
            metrics = [_metrics(r) for r in items]
            pending = [0] * (planned - len(metrics))
            return {
                key: mean([m[key] for m in metrics] + pending) for key in ("ttft", "tpot", "e2e")
            }

        buckets = defaultdict(list)
        for row in rows:
            buckets[self.requests[row["id"] - 1].kind].append(row)
        sizes = Counter(request.kind for request in self.requests)
        count = len(self.requests)
        values = {
            **averages(rows, count),
            **{k: averages(buckets[k], size) for k, size in sizes.items()},
            "throughput": 1000 * count / duration,
            "tokens_per_second": 1000 * sum(r.output_tokens for r in self.requests) / duration,
            "units": {obj["id"]: obj["unit"] for obj in self.scope["objectives"]},
        }
        if self.config["slo_ms"]:
            values["misses"] = sum(not self._slo(r) for r in rows)
            values["goodput"] = 1000 * (count - values["misses"]) / duration
        for obj in self.scope["objectives"]:
            if obj["key"] == matrix.GEOMEAN_RATE:
                if interrupted:
                    continue
                values[matrix.GEOMEAN_RATE] = matrix.geomean_rate(
                    {kind: values[kind]["e2e"] for kind in sizes}
                )
            service_measurement_metric(obj, values, optimistic=not complete)
        if interrupted:
            return document
        scenario = self.scope["scenario"]
        values.update(requests=count, successes=count, workload=scenario["workload"])
        document["scenarios"] = {scenario["id"]: values}
        return document


def verify(scope, doc, request_ids):
    ledger = service_io.read(Path(scope["ledger"]))
    if any(
        ledger[k] != scope[k] for k in ("binding", "protocol", "repetition", "config", "anchor")
    ):
        raise ValueError("S4 receipt mismatch")
    run = Measurement(scope, ledger["selected"])
    rows = ledger["rows"]
    starts = {row["id"]: row["start"] for row in rows}
    if (
        not isinstance(rows, list)
        or set(starts) != set(range(1, len(rows) + 1))
        or any(type(i) is not int or not service_io.finite_number(t) for i, t in starts.items())
    ):
        raise ValueError("Unaccounted S4 requests")
    last = -1
    signal = ledger["signal"]
    run.stopped_ms = ledger["stopped_ms"]
    for row in rows:
        if signal and signal["after"] == len(run.rows):
            index, pos, at = signal["id"], signal["position"], signal["ms"]
            stream = next((r for r in rows if r["id"] == index), None)
            if (
                stream is None
                or type(index) is not int
                or type(pos) is not int
                or not service_io.finite_number(at)
                or not last <= at <= row["end"]
                or not stream["first"] <= at <= stream["last"]
                or not 1 <= pos <= len(stream["sample"])
            ):
                raise ValueError("Invalid S4 token event")
            run.signal_point(
                index, stream["sample"][:pos], at, {i: t for i, t in starts.items() if t <= at}
            )
        if row["end"] < last:
            raise ValueError("Invalid S4 completion order")
        last = row["end"]
        run.finish(row, {i: t for i, t in starts.items() if t <= last})
    expected = run.result()
    if run.signal != signal or doc != expected:
        raise ValueError("S4 measurement does not match request evidence")
    if request_ids & run.request_ids:
        raise ValueError("S4 request reused across repetitions")
    request_ids.update(run.request_ids)
    return expected["s4"]


def converged(scope, document, rates, policy):
    if policy is None:
        return False
    primary = next(obj for obj in scope["objectives"] if obj["id"] == scope["ranking"][0])
    rates.append(service_measurement_metric(primary, document["scenarios"][primary["scenario"]]))
    return (len(rates) >= policy.get("minimum_waves", median_ci.MIN_WAVES)
            and median_ci.interval(rates, policy["ci_half_width_pct"])["converged"])


def check_windows(directory, execution, sampling):
    """Account for every measured and warmup process, including hidden trailing waves."""
    for prefix in ("warmup-", "measure-"):
        names = [s["id"] for s in execution["steps"] if s["id"].startswith(prefix)]
        count = sampling["warmups"] if prefix == "warmup-" else len(names)
        if (names != [f"{prefix}{i + 1:03d}" for i in range(count)]
                or {p.name for p in (directory / "execution").glob(prefix + "*")} != set(names)):
            raise ValueError("Missing or extra S4 measurement or warmup")


def verify_client(directory, step, doc, cwd):
    path = service_io.safe_path(directory, f"execution/{step['id']}/execution.json")
    process = service_io.read(path)
    if (step["status"] != "completed" or not service_io.same_json(step["result"], doc)
            or not service_client_completed(step, process)
            or process["result_path"] != str(path.with_name("result.json"))
            or (cwd is not None and process["cwd"] != str(cwd))):
        raise ValueError("Unverified S4 client process")


def replay_measurements(root, directory, settings, record, receipt, *, policy=None):
    """Return full repetitions or a verified stop pending service cleanup verification."""
    execution = record["execution"]
    repetitions = settings["sampling"][record["role"]]["repetitions"]
    measured = [s for s in execution["steps"] if s["id"].startswith("measure-")]
    count = execution.get("s4_stop", {}).get("repetition", len(measured) if policy else repetitions)
    sampling = settings["sampling"]
    private = request_level(sampling)
    if ((private and execution.get("client_cleanup_verified") is not True)
            or type(count) is not int or not 1 <= count <= repetitions or len(measured) != count):
        raise ValueError("Unverified S4 client or repetition count")
    cwd = None
    if private:
        cwd = service_io.safe_path(root, record.get("protocol_path", "frozen/protocol"))
    elif record["kind"] == "baseline_launch":
        cwd = directory / "workspace"
    docs, request_ids = [], set()
    for i, step in enumerate(measured, 1):
        name = f"measure-{i:03d}"
        doc = receipt(name)
        if step["id"] != name:
            raise ValueError("Missing or reordered S4 measurement")
        verify_client(directory, step, doc, cwd)
        if "s4" not in sampling:
            docs.append(doc)
            continue
        scope = context(
            root, directory, settings, record, execution["binding"], docs,
            controlled=controlled(record, execution),
            final_baseline=execution.get("final_baseline"),
            calibration=execution.get("s4_calibration", False),
        )
        summary = verify(scope, doc, request_ids)
        if summary["interrupted"]:
            rates = []
            if policy and any(converged(scope, prior, rates, policy) for prior in docs):
                raise ValueError("Extra S4 measurements after convergence")
            skipped = [s for s in execution["steps"]
                       if s["id"] in ("quality", "profile", "screening_checks")]
            if (i != count or record.get("selected")
                    or record["assessment"] != stop_assessment(summary)
                    or execution.get("s4_stop") != summary
                    or execution["measurements"] is not None
                    or execution["quality_score"] is not None
                    or [s["id"] for s in skipped] != ["quality", "profile"]
                    or any(s["status"] != "skipped" or s.get("reason") != "s4_early_stop"
                           for s in skipped)):
                raise ValueError("Contradictory S4 interruption evidence")
            return None
        docs.append(doc)
    return docs


def quality_result(settings, binding, documents, *, review=None):
    expected = settings["quality"]
    if not documents or any(doc["binding"] != binding for doc in documents):
        raise ValueError("Incomplete S4 quality evidence")
    violations = int((review or {}).get("review_required", False))
    if "request_profile" in settings["sampling"]:
        if review is None:
            raise ValueError("Missing S4 task review")
    else:
        for doc in documents:
            wave = doc["s4"]
            if (not wave["complete"] or wave["interrupted"]
                    or wave["samples"] != expected["samples"]):
                raise ValueError("Incomplete S4 quality evidence")
            violations += wave["violations"]
    return {
        "binding": binding,
        "status": "completed",
        **{key: expected[key] for key in ("dataset", "scorer", "samples", "unit")},
        "violations": violations,
    }
