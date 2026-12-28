"""Frozen service request cohorts and private, stratified selection for S4."""

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from random import SystemRandom
from statistics import geometric_mean

from ..records.service_io import finite_number
from . import median_ci

_LENGTHS = {
    "short": (128, 512, 256, 1025, 2048, 2048),
    "mixed": (256, 2048, 1024, 4097, 8192, 16384),
    "long": (256, 2048, 1024, 4097, 8192, 32768),
}
GEOMEAN_RATE = "geomean_e2e_rate"
_OUTPUTS = {"S": 16, "M": 24, "P": 24, "D": 64, "X": 24, "H1": 48, "H2": 48}
_MEDIA = {
    "I": {"images": 1, "resolution": 448},
    "I+": {"images": 1, "resolution": 896},
    "U": {"samples": 32000, "rate": 16000, "channels": 1},
    "U+": {"samples": 96000, "rate": 16000, "channels": 1},
    "V": {"frames": 4, "resolution": 336, "seconds": 2},
    "V+": {"frames": 8, "resolution": 336, "seconds": 2},
}
QUALITY_COMMAND = [
    "{python}",
    "-m",
    "inferrsi.harness.executor.serving.s4",
    "{protocol}",
    "{result}",
]


@dataclass(frozen=True)
class Request:
    """The ordinal maps to retained protocol inputs, never to a wire-level probe flag."""

    ordinal: int
    group: int
    kind: str
    input_tokens: int
    output_tokens: int
    prefix_tokens: int

    @property
    def media(self):
        return _MEDIA[self.kind].copy() if self.kind in _MEDIA else None


def matrix(profile):
    if profile == "media":
        rows = ["I U V"] * 2 + ["I+ U+ V+ I U V"] * 2
        sizes = {}
    else:
        rows = ["M S P S"] * 4 + ["H1 X H2 D D X S S"] * 2
        sizes = dict(zip(("S", "M", "D", "X", "H1", "H2"), _LENGTHS[profile], strict=True))
        sizes["P"] = sizes["M"]
    requests = []
    for group, row in enumerate(rows, 1):
        for kind in row.split():
            requests.append(
                Request(
                    len(requests) + 1,
                    group,
                    kind,
                    sizes.get(kind, 64),
                    _OUTPUTS.get(kind, 24),
                    sizes[kind] // 2 if kind in ("M", "P") else 0,
                )
            )
    return requests


def check_execution(request, row, top_k, *, scored=True):
    times = [row[k] for k in ("start", "first", "last", "end")]
    if not all(finite_number(t) and t >= 0 for t in times) or times != sorted(times):
        raise ValueError("Invalid S4 timing")
    check_work(request, row, top_k, scored=scored)


def check_work(request, row, top_k, *, scored=True):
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
    elif kind == "X" and scored and row.get("chunks", 0) < 2:
        raise ValueError("Missing S4 chunk boundary")
    elif kind == "D" and scored and not 4 <= row.get("overlap_steps", 0) <= request.output_tokens:
        raise ValueError("Missing S4 concurrent decode")
    elif kind.startswith("H") and row.get("kv_tokens", 0) < request.input_tokens:
        raise ValueError("Missing S4 long-context evidence")


def select(requests, rng=None):
    """Balance the two late cohorts without exposing private selection to the service."""
    rng = rng or SystemRandom()
    chosen = []
    heavy = rng.choice(("BBC", "BCB", "CBB", "BCC", "CBC", "CCB"))
    if len(requests) == 18:
        for i, phase in enumerate(heavy, 1):
            chosen.extend(
                [
                    rng.choice((i, i + 3)),
                    i + (6 if phase == "B" else 9),
                    i + (15 if phase == "B" else 12),
                ]
            )
    else:
        omit_m, omit_p = rng.sample(range(4), 2)
        for i in range(4):
            base = i * 4
            chosen.append(base + rng.choice((2, 4)))
            if i != omit_m:
                chosen.append(base + 1)
            if i != omit_p:
                chosen.append(base + 3)
        for group, phase in ((5, "B"), (6, "C")):
            for kind, double in zip("SDXH", "-" + heavy, strict=True):
                pool = [r.ordinal for r in requests if r.group == group and r.kind[0] == kind]
                chosen.extend(rng.sample(pool, 2 if double == phase else 1))
    return sorted(chosen)


def check_selection(requests, selected):
    if (
        not isinstance(selected, list)
        or any(type(i) is not int for i in selected)
        or selected != sorted(set(selected))
    ):
        raise ValueError("Invalid S4 selection")
    items = [r for r in requests if r.ordinal in selected]
    if len(items) != len(selected):
        raise ValueError("Unknown S4 request")
    if len(requests) == 18:
        valid = (
            Counter((max(2, r.group), r.kind[0]) for r in items)
            == Counter((g, k) for g in (2, 3, 4) for k in "IUV")
            and sorted(r.kind for r in items if r.kind.endswith("+")) == ["I+", "U+", "V+"]
            and {r.group for r in items if r.kind.endswith("+")} == {3, 4}
        )
    else:
        counts = Counter(r.kind[0] for r in items)
        valid = (
            counts == Counter("SSSSSSMMMPPPDDDXXXHHH")
            and sorted(r.group for r in items if r.kind == "S") == list(range(1, 7))
            and {r.group for r in items if r.kind in ("M", "P")} == {1, 2, 3, 4}
            and all({r.group for r in items if r.kind[0] == k} == {5, 6} for k in "DXH")
            and sum(r.group == 5 for r in items) in (5, 6)
        )
    if not valid:
        raise ValueError("Incomplete S4 strata")


def quality(profile):
    return {
        "mode": "absolute",
        "dataset": profile,
        "scorer": "s4-v1",
        "key": "violations",
        "unit": "count",
        "samples": 9 if profile == "media" else 21,
        "direction": "minimize",
        "threshold": 0,
    }


def builtin(settings):
    return settings.get("commands", {}).get("quality") == QUALITY_COMMAND


def geomean_rate(latencies):
    """The ratio of two reciprocal geometric means equals the geometric mean of speedups."""
    if not latencies or any(not finite_number(v) or v <= 0 for v in latencies.values()):
        raise ValueError("S4 requires positive finite E2E latency in every bucket")
    return 1000 / geometric_mean(latencies.values())


def compare_buckets(obj, measured, parent, initial, *, final=None):
    """Apply the latency cap independently to each reference before admitting a gain."""
    name = obj["id"]
    report = {"buckets": {}}
    references = (("parent", parent), ("initial", initial), ("final_baseline", final))
    for kind, limit in obj["bucket_regression_pct"].items():
        value = measured["s4_e2e_ms"][kind]
        row = {"e2e_ms": value, "regression_limit_pct": limit, "limits_passed": True}
        factor = 1 + Decimal(str(limit)) / 100
        for label, ref in references:
            if ref is None:
                continue
            base = ref["s4_e2e_ms"][kind]
            row[f"{label}_speedup"] = base / value
            row["limits_passed"] &= Decimal(str(value)) <= factor * Decimal(str(base))
        report["buckets"][kind] = row
    for label, ref in references:
        if ref is not None:
            report[f"{label}_speedup"] = measured["values"][name] / ref["values"][name]
    return report


def _validate_gain(settings, obj):
    if (settings["ranking"][0] != obj["id"] or not obj["gain"]
            or any(other["gain"] for other in settings["objectives"] if other is not obj)
            or obj["threshold_type"] != "relative_percent"
            or obj["direction"] != "maximize"):
        raise ValueError("Expected a sole relative-percent maximizing primary gain")


def validate_rate(settings, obj):
    _validate_gain(settings, obj)
    if obj["unit"] != "1/s":
        raise ValueError("Use the S4 geometric mean rate as the sole primary gain")


def validate_bucket_limits(obj, profile):
    caps = obj.get("bucket_regression_pct")
    if (not isinstance(caps, dict) or set(caps) != {r.kind for r in matrix(profile)}
            or any(not finite_number(v) or v < 0 for v in caps.values())):
        raise ValueError("Declare a nonnegative S4 regression limit for every bucket")


def freeze_policy(settings):
    primary = next(obj for obj in settings["objectives"] if obj["id"] == settings["ranking"][0])
    if primary["key"] != GEOMEAN_RATE or primary["aggregate"] != "median":
        return {"sampling": "fixed", "reason": "requires_median_geomean_e2e_rate"}
    sampling = settings["sampling"]
    if any(sampling[role]["repetitions"] < median_ci.MIN_WAVES
           for role in ("baseline", "candidate", "final")):
        return {"sampling": "fixed", "reason": "insufficient_wave_budget",
                "minimum_per_role": median_ci.MIN_WAVES}
    return {"sampling": "adaptive", "ci_half_width_pct": sampling["s4"].get(
        "ci_half_width_pct", median_ci.DEFAULT_HALF_WIDTH_PCT,
    )}


def sampling_policy(settings, *, legacy=False):
    """A complete wave covers every scenario. Adaptive budgets are per launch and role."""
    sampling = settings["sampling"]
    enabled = sampling.get("adaptive", False)
    if type(enabled) is not bool:
        raise ValueError("sampling.adaptive must be a boolean")
    reject = sampling.get("early_reject", False)
    if type(reject) is not bool or (reject and (not enabled or legacy)):
        raise ValueError("sampling.early_reject requires adaptive sampling")
    minimum = 1
    for scenario in settings["scenarios"]:
        count = scenario.get("minimum_waves", 1)
        if type(count) is not int or count < 1:
            raise ValueError("Declare positive minimum_waves for each required scenario")
        minimum = max(minimum, count)
    for role in ("baseline", "candidate", "final"):
        required = minimum
        if enabled:
            floor = (median_ci.CANDIDATE_MIN if role == "candidate" and not legacy
                     else median_ci.MIN_WAVES)
            required = max(minimum, floor)
        if sampling[role]["repetitions"] < required:
            raise ValueError(f"S4 {role} budget requires at least {required} waves")
    matrix = sampling.get("s4", {})
    if not enabled:
        if "ci_half_width_pct" in sampling or "ci_half_width_pct" in matrix:
            raise ValueError("ci_half_width_pct requires sampling.adaptive=true")
        return {"sampling": "fixed"}
    if "ci_half_width_pct" in matrix and "ci_half_width_pct" in sampling:
        raise ValueError("Declare ci_half_width_pct only once")
    width = sampling.get("ci_half_width_pct",
                         matrix.get("ci_half_width_pct", median_ci.DEFAULT_HALF_WIDTH_PCT))
    if not finite_number(width) or width <= 0:
        raise ValueError("ci_half_width_pct must be a positive percentage")
    primary = next(obj for obj in settings["objectives"] if obj["id"] == settings["ranking"][0])
    if primary["aggregate"] != "median" or primary["domain"]["min"] < 0 or not primary["gain"]:
        raise ValueError("Adaptive sampling requires a positive median primary gain metric")
    if reject:
        _validate_gain(settings, primary)
    candidate = {"confidence": 0.90, "minimum_waves": max(minimum, median_ci.CANDIDATE_MIN),
                 "early_reject": reject}
    return {"sampling": "adaptive", "ci_half_width_pct": width,
            **({} if legacy else {"candidate": candidate}),
            **({"minimum_waves": minimum} if minimum > median_ci.MIN_WAVES else {})}


def frozen_policy(plan, stage_id):
    policies = plan.get("s4_policy")
    if plan.get("baseline_rule"):
        policy = sampling_policy(plan["evaluation_settings"],
                                 legacy=plan["baseline_rule"] == "paired-service/v1")
        if not policies or ((stage_id is None or stage_id in policies)
                            and policies.get(stage_id or "initial") != policy):
            raise ValueError("Incompatible frozen S4 sampling policy")
        return policy
    if not policies or "s4" not in plan["evaluation_settings"]["sampling"]:
        return None
    if stage_id is not None and stage_id not in policies:
        # Execution and replay bind evaluation_settings to the appended stage's frozen protocol.
        return freeze_policy(plan["evaluation_settings"])
    return policies[stage_id or "initial"]


def validate(settings):
    sampling = settings["sampling"]
    task = "request_profile" in sampling
    if "s4" not in sampling and not task:
        if builtin(settings) or settings["quality"].get("scorer") == "s4-v1":
            raise ValueError("Missing S4 configuration")
        return
    config = sampling.get("s4", {})
    if not isinstance(config, dict) or task and "s4" in sampling:
        raise ValueError("Incompatible S4 request profiles")
    profile = sampling["request_profile"] if task else config.get("profile")
    if profile not in (*_LENGTHS, "media"):
        raise ValueError("Unknown S4 profile")
    expected = quality(profile)
    if builtin(settings) != (settings["quality"].get("scorer") == "s4-v1") or (
        builtin(settings) and settings["quality"] != expected
    ):
        raise ValueError("Invalid S4 quality contract")
    count = len(matrix(profile))
    scenarios = settings["scenarios"]
    if len(scenarios) != 1 or any(
        scenarios[0][k] != count for k in ("requests", "required_successes")
    ):
        raise ValueError("S4 requires one complete matrix per repetition")
    for obj in settings["objectives"]:
        if obj["key"] == GEOMEAN_RATE:
            validate_rate(settings, obj)
            validate_bucket_limits(obj, profile)
        elif "bucket_regression_pct" in obj:
            raise ValueError("S4 bucket limits require the geometric mean rate")
    if task:
        return
    top_k = config.get("top_k")
    if type(top_k) is not int or top_k not in (0, 5, 20):
        raise ValueError("S4 requires explicit top_k")
    fields = {
        "profile",
        "top_k",
        "stop",
        "phase",
        "noise_pct",
        "regression_pct",
        "interval_ms",
        "burst_gap_ms",
        "concurrency",
        "max_divergences",
        "slo_ms",
        "max_lag_ms",
        "ci_half_width_pct",
    }
    if "ci_half_width_pct" in config:
        width = config["ci_half_width_pct"]
        if sampling.get("adaptive"):
            sampling_policy(settings)
        elif (not finite_number(width) or width <= 0
              or freeze_policy(settings)["sampling"] != "adaptive"):
            raise ValueError("Adaptive S4 needs a positive ci_half_width_pct, the median "
                             "balanced rate and at least seven waves per role")
    if top_k:
        fields.update(("max_tv", "mean_tv", "max_mass_delta", "require_full_tv"))
        if type(config.get("require_full_tv", False)) is not bool:
            raise ValueError("Invalid S4 TV mode")
    else:
        fields.add("token_only_reason")
        reason = config.get("token_only_reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Declare the S4 token-only alternative")
    if config.keys() - fields:
        raise ValueError("Unknown S4 configuration option")
    concurrency = config.get("concurrency", count)
    if type(concurrency) is not int or not 1 <= concurrency <= count:
        raise ValueError("Invalid S4 concurrency")
    if profile != "media" and concurrency < 2:
        raise ValueError("S4 concurrent decode requires at least two requests in flight")
    if config.get("stop") not in ("observe", "enforce") or config.get("phase") not in (
        "A",
        "B",
        "C",
    ):
        raise ValueError("Invalid S4 stopping policy")
    noise = config.get("noise_pct")
    if not isinstance(noise, list) or len(noise) != (0 if profile == "media" else 4):
        raise ValueError("Declare S4 cohort noise")
    for value in (
        *noise,
        config.get("regression_pct"),
        config.get("interval_ms"),
        config.get("burst_gap_ms"),
    ):
        if not finite_number(value) or value < 0:
            raise ValueError("Invalid S4 calibration")
    if config["burst_gap_ms"] > config["interval_ms"]:
        raise ValueError("Invalid S4 burst spacing")
    if config["interval_ms"] > 0:
        if (
            concurrency < count
            or not finite_number(config.get("max_lag_ms"))
            or config["max_lag_ms"] <= 0
        ):
            raise ValueError("Open-loop S4 requires uncapped dispatch and a lag tolerance")
    elif "max_lag_ms" in config:
        raise ValueError("Dispatch lag is only defined for open-loop S4")
    if type(config.get("max_divergences")) is not int or config["max_divergences"] < 0:
        raise ValueError("Invalid S4 divergence budget")
    if top_k:
        for key in ("max_tv", "mean_tv", "max_mass_delta"):
            if not finite_number(config.get(key)) or not 0 <= config[key] <= 1:
                raise ValueError("Invalid S4 probability tolerance")
    slo = config.get("slo_ms")
    if not isinstance(slo, dict) or any(
        k not in ("ttft", "e2e", "tpot") or not finite_number(v) or v <= 0 for k, v in slo.items()
    ):
        raise ValueError("Invalid S4 latency objectives")
    for obj in settings["objectives"]:
        if obj["key"] == GEOMEAN_RATE:
            continue
        bucket, _, key = obj["key"].rpartition(".")
        if bucket or "." in obj["key"]:
            if bucket not in {r.kind for r in matrix(profile)} or key not in (
                "ttft",
                "tpot",
                "e2e",
            ):
                raise ValueError("Unsupported S4 bucket metric")
        if key not in (
            "e2e",
            "tpot",
            "ttft",
            "throughput",
            "goodput",
            "tokens_per_second",
            "misses",
        ):
            raise ValueError("Unsupported S4 metric")
        if key in ("goodput", "misses") and not slo:
            raise ValueError("S4 goodput requires SLOs")
        lower = key in ("e2e", "tpot", "ttft", "misses")
        if obj["direction"] != ("minimize" if lower else "maximize"):
            raise ValueError("Inverted S4 objective")
        unit = {"misses": "count", "tokens_per_second": "tokens/s"}.get(
            key, "ms" if lower else "req/s"
        )
        if obj["unit"] != unit:
            raise ValueError("Invalid S4 metric unit")
