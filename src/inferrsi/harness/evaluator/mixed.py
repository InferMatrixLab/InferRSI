"""Calibrate a mixed S4 task before freezing it and review complete service windows."""

import math
import re
from copy import deepcopy
from dataclasses import asdict, dataclass
from statistics import mean, median

from ..records.service_io import finite_number, same_json
from . import median_ci
from ._s4_matrix import GEOMEAN_RATE, check_selection, geomean_rate, matrix

KL_SCHEMA = "mixed-baseline/v3"
_MAX_MASS = 1 + 1e-6


@dataclass(frozen=True)
class Policy:
    """Percentage points for CI precision. None replays the original fixed-window policy."""

    schema = KL_SCHEMA
    top5_coefficient: float = 0.965
    spread_pct: float = 1.5
    median_spread_pct: float = 0.5
    max_pilots: int = 16
    ci_half_width_pct: float | None = median_ci.DEFAULT_HALF_WIDTH_PCT

    def __post_init__(self):
        if not finite_number(self.top5_coefficient) or not 0 < self.top5_coefficient <= 1:
            raise ValueError("top5_coefficient must be in (0, 1]")
        if not all(finite_number(x) and x >= 0 for x in (self.spread_pct, self.median_spread_pct)):
            raise ValueError("Invalid mixed stability limits")
        if type(self.max_pilots) is not int or self.max_pilots < 6:
            raise ValueError("Need at least six mixed pilots")
        if self.ci_half_width_pct is not None:
            if not finite_number(self.ci_half_width_pct) or self.ci_half_width_pct <= 0:
                raise ValueError("ci_half_width_pct must be a positive percentage")
            if self.max_pilots < median_ci.MIN_WAVES:
                raise ValueError("Median confidence sequence needs at least seven waves")

    @classmethod
    def from_frozen(cls, config):
        return cls(**{"ci_half_width_pct": None, **config})

    def frozen(self):
        values = asdict(self)
        if self.ci_half_width_pct is None:
            del values["ci_half_width_pct"]
        else:
            del values["spread_pct"], values["median_spread_pct"]
        return values


def _spread(values):
    return 100 * (max(values) - min(values)) / median(values)


def _baseline_binding(binding):
    if (
        not isinstance(binding, dict) or not same_json(binding, binding)
        or any(not isinstance(binding.get(k), str) or not binding[k].strip()
               for k in ("revision", "service_id"))
        or not isinstance(binding.get("conditions"), dict)
        or not binding["conditions"]
        or not isinstance(binding.get("effective_config"), dict)
        or not same_json(
            binding["conditions"].get("effective_config", binding["effective_config"]),
            binding["effective_config"],
        )
    ):
        raise ValueError("Incomplete mixed baseline identity")
    return {k: binding[k] for k in ("revision", "service_id", "conditions", "effective_config")}


def _independent_service(plan, binding):
    pilot = _baseline_binding(plan.get("pilot_binding"))
    actual = _baseline_binding(binding)
    service = actual["service_id"]
    if (
        service == pilot["service_id"]
        or service == plan.get("prefix_confirmation", {}).get("service_id")
        or not same_json(actual, {**pilot, "service_id": service})
    ):
        raise ValueError("Expected an independent matching baseline")
    return service


def summarize_aa(plan, activations):
    """Check each launch, its formal waves and the digest of its actual local input."""
    services = set()
    medians, counts, waves = [], [], []
    for binding, documents, workload_sha256 in activations:
        service = _independent_service(plan, binding)
        if service in services:
            raise ValueError("Expected independent matching A/A baselines")
        services.add(service)
        if not documents or any(
            not isinstance(doc, dict) or not same_json(doc.get("binding"), binding)
            for doc in documents
        ):
            raise ValueError("Unbound A/A measurements")
        report = review(plan, documents, workload_sha256=workload_sha256)
        medians.append(report["median"])
        counts.append(len(report["rates"]))
        waves.extend(report["rates"])
    if len(medians) < 2:
        raise ValueError("A/A calibration requires at least two independent starts")
    return {
        "baseline_samples": medians,
        "median": median(medians),
        "median_spread_pct": _spread(medians),
        "wave_counts": counts,
        "wave_spread_pct": _spread(waves),
    }


def _schedule(rates, policy, accuracy_first):
    if policy.ci_half_width_pct is not None:
        ci = median_ci.interval(rates, policy.ci_half_width_pct)
        if not ci["converged"]:
            return None
        return {
            "sampling": {"warmups": 1, "repetitions": policy.max_pilots},
            "median_ci": ci,
        }
    for start in range(len(rates) - 5):
        tail = rates[start:]
        if _spread(tail) > policy.spread_pct:
            continue
        for n in (3, 5, 7):
            if len(tail) < 2 * n:
                break
            medians = [median(tail[i : i + n]) for i in range(len(tail) - n + 1)]
            if _spread(medians) <= policy.median_spread_pct:
                return {
                    "sampling": {
                        "warmups": 1 + start + (0 if accuracy_first else n),
                        "repetitions": n,
                    },
                    "first_stable_pilot": start + 1,
                    "spread_pct": _spread(tail),
                    "median_spread_pct": _spread(medians),
                }
        break
    return None


def _token(value):
    if type(value) is not int or value < 0:
        raise ValueError("Invalid mixed token ID")
    return value


class NonfinitePrediction(ValueError):
    """A task response contained a nonfinite log probability."""


def _scores(pairs, *, supplemental=False):
    values = {}
    for token, score in pairs:
        if isinstance(score, float) and not math.isfinite(score):
            source = "supplemental" if supplemental else "Top-5"
            raise NonfinitePrediction(f"Nonfinite {source} log probability")
        values[_token(token)] = score
    return values


def prediction(step, *, allow_extra=False):
    if not isinstance(step, (list, tuple)) or not (
        len(step) == 2 or (allow_extra and len(step) == 3)
    ):
        raise ValueError("Invalid mixed prediction")
    chosen, top = step[:2]
    if not isinstance(top, list) or len(top) != 5:
        raise ValueError("Expected five raw predictions")
    scores = _scores(top)
    if (
        len(scores) != 5
        or not all(finite_number(x) and x <= 0 for x in scores.values())
        or scores.get(_token(chosen)) != max(scores.values())
    ):
        raise ValueError("Invalid or non-greedy mixed top-5")
    extra = {}
    if len(step) == 3:
        pairs = step[2]
        if not isinstance(pairs, list) or len(pairs) > 5:
            raise ValueError("Invalid supplemental mixed logprobs")
        extra = _scores(pairs, supplemental=True)
        if (len(extra) != len(pairs) or scores.keys() & extra.keys()
                or any(not finite_number(x) or x > min(scores.values()) for x in extra.values())):
            raise ValueError("Invalid supplemental mixed logprobs")
    excess = math.fsum(math.exp(x) for x in (*scores.values(), *extra.values())) > _MAX_MASS
    return (chosen, scores, extra), excess


def _wave(document, ids, binding, workload, *, allow_extra):
    cases = matrix("mixed")
    scenario = document["scenarios"]["mixed"]
    rows = document["requests"]
    if (
        document["status"] != "completed"
        or not binding
        or not same_json(document["binding"], binding)
        or scenario["workload"] != workload
        or not workload
        or scenario["requests"] != len(cases)
        or scenario["successes"] != len(cases)
        or len(rows) != len(cases)
    ):
        raise ValueError("Incomplete or incompatible mixed wave")
    rate = scenario[GEOMEAN_RATE]
    observed = geomean_rate({case.kind: scenario[case.kind]["e2e"] for case in cases})
    if not finite_number(rate) or rate <= 0 or not math.isclose(rate, observed):
        raise ValueError("Invalid mixed rate")
    samples, excess = request_samples(cases, rows, ids, allow_extra=allow_extra)
    return rate, samples, excess


def request_samples(cases, rows, ids, *, allow_extra, allow_nonfinite=False):
    """Validate task rows before comparing the selected outputs across activations."""
    samples, excess = {}, 0
    for case, row in zip(cases, rows, strict=True):
        key = row["request_id"]
        if (
            not isinstance(key, str)
            or not key.strip()
            or key in ids
            or type(row["ordinal"]) is not int
            or row["ordinal"] != case.ordinal
            or row["kind"] != case.kind
            or row["input_tokens"] != case.input_tokens
            or row["output_tokens"] != case.output_tokens
            or row["top_k"] != 5
        ):
            raise ValueError("Invalid or reused mixed request")
        ids.add(key)
        if "sample" in row:
            if len(row["sample"]) != case.output_tokens:
                raise ValueError("Incomplete mixed sample")
            steps = []
            for step in row["sample"]:
                if (allow_nonfinite and isinstance(step, list) and len(step) == 2
                        and step[1] == "nonfinite"):
                    steps.append((_token(step[0]), None, {}))
                else:
                    parsed, error = prediction(step, allow_extra=allow_extra)
                    steps.append(parsed)
                    excess += error
            samples[str(case.ordinal)] = steps
    if len(samples) != len(cases):
        check_selection(cases, list(map(int, samples)))
    return samples, excess


def _compare(reference, wave, *, track_divergence=False):
    if wave.keys() != reference.keys():
        raise ValueError("Mixed request selection changed")
    scores, lengths, diverged = {}, {}, []
    logprobs_match = True
    for key, base in reference.items():
        hits = []
        for left, right in zip(base, wave[key], strict=True):
            hits.append(len(set(left[1]).intersection(right[1])) / 5)
            if track_divergence and logprobs_match:
                # A dropped baseline ID needs its observed score even if the choice agrees.
                observed = right[1] | right[2]
                logprobs_match = all(observed.get(i) == x for i, x in left[1].items())
            if left[0] != right[0]:
                diverged.append(key)
                break
        scores[key], lengths[key] = mean(hits), len(hits)
    result = {"overlap": mean(scores.values()), "by_request": scores, "compared": lengths}
    if track_divergence:
        result.update(diverged=diverged, logprobs_match=logprobs_match)
    return result


def _truncated_kl(base, actual):
    """Forward KL on the baseline's five IDs plus the remaining vocabulary."""
    if not base.keys() <= actual.keys():
        return None
    p = {i: math.exp(x) for i, x in base.items()}
    q = {i: math.exp(x) for i, x in actual.items()}
    mass = math.fsum(p.values())
    if mass > _MAX_MASS or math.fsum(q.values()) > _MAX_MASS:
        return None
    terms = [p[i] * (base[i] - actual[i]) for i in base]
    if mass < 1:
        q_mass = math.fsum(q[i] for i in base)
        if q_mass >= 1:
            return None
        terms.append((1 - mass) * (math.log1p(-mass) - math.log1p(-q_mass)))
    return max(0.0, math.fsum(terms))


def _wave_kl(reference, sample, compared):
    """Use the Top-5 comparison's common histories, including the first differing step."""
    means, peak, missing = [], 0.0, 0
    for key, count in compared.items():
        values = []
        for i in range(count):
            base = reference[key][i][1]
            _, top, extra = sample[key][i]
            value = _truncated_kl(base, top | extra)
            if value is None:
                missing += 1
            else:
                values.append(value)
        if values:
            means.append(mean(values))
            peak = max(peak, max(values))
    if missing:
        return {"missing": missing, "mean": None, "max": None}
    return {"missing": 0, "mean": mean(means), "max": peak}


def validate_kl_limits(limits):
    if limits is None:
        raise ValueError("INCONCLUSIVE: incomplete mixed KL calibration")
    if (not isinstance(limits, dict) or limits.keys() != {"mean", "max"}
            or not all(map(finite_number, limits.values()))
            or not 0 <= limits["mean"] <= limits["max"]):
        raise ValueError("Invalid mixed KL limits")


def _pilot_limits(observed):
    for wave in observed:
        if type(wave["missing"]) is not int or wave["missing"] < 0:
            raise ValueError("Invalid mixed KL coverage")
        if wave["missing"]:
            if wave["mean"] is not None or wave["max"] is not None:
                raise ValueError("Unexpected partial mixed KL statistics")
        else:
            validate_kl_limits({"mean": wave["mean"], "max": wave["max"]})
    if any(w["missing"] for w in observed):
        return None
    return {k: max(w[k] for w in observed) for k in ("mean", "max")}


def _tokens(sample):
    return {k: [step[0] for step in steps] for k, steps in sample.items()}


def _common_prefixes(reference, differences, count):
    if not isinstance(differences, dict) or differences.keys() != {
        k for k, tokens in reference.items() if tokens
    }:
        raise ValueError("Missing mixed prefix evidence")
    prefixes = {}
    for key, tokens in reference.items():
        positions = differences.get(key, [])
        if not isinstance(positions, list) or len(positions) != (count if tokens else 0):
            raise ValueError("Wrong mixed prefix observation count")
        offsets = [p for p in positions if p is not None]
        if any(type(p) is not int or not 1 <= p <= len(tokens) for p in offsets):
            raise ValueError("Invalid mixed first difference")
        prefixes[key] = tokens[: min(offsets) - 1] if offsets else tokens
    return prefixes


def calibrate(next_wave, *, workload_sha256, policy=Policy(), accuracy_first=False, kl_limits=None):
    """After priming and optional QA, collect pilots until a schedule can be frozen."""
    if (
        not isinstance(workload_sha256, str)
        or not re.fullmatch("[a-f0-9]{64}", workload_sha256)
        or type(accuracy_first) is not bool
    ):
        raise ValueError("Invalid mixed calibration inputs")
    if kl_limits is not None:
        validate_kl_limits(kl_limits)
        kl_limits = kl_limits.copy()
    ids, waves, rates, excess = set(), [], [], []
    for i in range(1, policy.max_pilots + 1):
        doc = next_wave(i)
        if i == 1:
            binding = deepcopy(doc["binding"])
            pilot_binding = _baseline_binding(binding)
            workload = doc["scenarios"]["mixed"]["workload"]
        rate, sample, errors = _wave(doc, ids, binding, workload, allow_extra=True)
        if waves and sample.keys() != waves[0].keys():
            raise ValueError("Mixed request selection changed")
        waves.append(sample)
        rates.append(rate)
        excess.append(errors)
        schedule = _schedule(rates, policy, accuracy_first)
        if schedule:
            break
    else:
        if policy.ci_half_width_pct is not None:
            raise median_ci.Unconverged(median_ci.interval(rates, policy.ci_half_width_pct))
        raise ValueError("INCONCLUSIVE: mixed pilots did not stabilize within budget")

    return {
        "schema": policy.schema,
        "pilot_binding": pilot_binding,
        "workload": workload,
        "workload_sha256": workload_sha256,
        "accuracy_first": accuracy_first,
        "policy": policy.frozen(),
        **schedule,
        "pilot_rates": rates,
        "mass_excess_steps": excess,
        **calibrate_outputs(waves, policy.top5_coefficient, kl=True, kl_limits=kl_limits),
    }


def calibrate_outputs(waves, coefficient, *, kl=False, kl_limits=None):
    """Compare the fixed window to its first wave without scoring the anchor against itself."""
    if len(waves) < 2:
        raise ValueError("Calibration requires a reference and an independent observation")
    reference = waves[0]
    comparisons = [_compare(reference, wave) for wave in waves[1:]]
    overlaps = [c["overlap"] for c in comparisons]
    average = mean(overlaps)
    if average <= 0:
        raise ValueError("INCONCLUSIVE: no baseline top-5 agreement")
    result = {
        "reference": reference,
        "retained_tokens": sum(map(len, reference.values())),
        "overlaps": overlaps,
        "mean_overlap": average,
        "threshold": average * coefficient,
    }
    if kl:
        pilot_kl = None
        if kl_limits is None:
            pilot_kl = [_wave_kl(reference, wave, c["compared"])
                        for wave, c in zip(waves[1:], comparisons, strict=True)]
            kl_limits = _pilot_limits(pilot_kl)
        result.update(kl_limits=kl_limits, pilot_kl=pilot_kl, reference={
            k: [[chosen, [[i, scores[i]] for i in sorted(scores)]] for chosen, scores, _ in steps]
            for k, steps in reference.items()
        })
    return result


def kl_reference(reference):
    return {k: [prediction(step)[0] for step in steps] for k, steps in reference.items()}


def review_prefixes(prefixes, outputs):
    """Review just the committed token IDs. Positions are one-based."""
    if not prefixes or not outputs or any(w.keys() != prefixes.keys() for w in outputs):
        raise ValueError("Missing or changed prefix selection")
    first, alerts, missing = {}, [], []
    for key, prefix in prefixes.items():
        if not prefix:
            missing.append(key)
            continue
        positions = []
        for wave in outputs:
            tokens = wave[key]
            if len(tokens) < len(prefix):
                raise ValueError("Truncated mixed output")
            positions.append(
                next(
                    (
                        i
                        for i, (a, b) in enumerate(zip(prefix, tokens), 1)
                        if _token(a) != _token(b)
                    ),
                    None,
                )
            )
        first[key] = positions
        if sum(p is not None for p in positions) > len(outputs) // 2:
            alerts.append(key)
    return {"first_difference": first, "alerts": alerts, "missing": missing}


def validate_plan(plan):
    """Verify the frozen calibration and return the reference used for scoring."""
    kl = plan["schema"] == KL_SCHEMA
    if kl or "pilot_binding" in plan or "pilot_first_difference" in plan:
        _baseline_binding(plan.get("pilot_binding"))
    policy = Policy.from_frozen(plan["policy"])
    rates, overlaps = plan["pilot_rates"], plan["overlaps"]
    qa = plan["accuracy_first"]
    if (
        type(qa) is not bool
        or not 6 <= len(rates) <= policy.max_pilots
        or not all(finite_number(r) and r > 0 for r in rates)
    ):
        raise ValueError("Invalid mixed pilot evidence")
    schedule = _schedule(rates, policy, qa)
    legacy_schema = "mixed-baseline/v2" if adaptive(plan) else "mixed-baseline/v1"
    if (
        plan["schema"] not in (KL_SCHEMA, legacy_schema)
        or policy.frozen() != plan["policy"]
        or not schedule
        or any(_schedule(rates[:i], policy, qa) for i in range(6, len(rates)))
        or any(plan[k] != v for k, v in schedule.items())
        or len(overlaps) != len(rates) - (1 if kl else schedule.get("first_stable_pilot", 1))
        or not all(finite_number(x) and 0 <= x <= 1 for x in overlaps)
        or plan["mean_overlap"] != mean(overlaps)
        or not plan["mean_overlap"] > 0
        or plan["threshold"] != plan["mean_overlap"] * policy.top5_coefficient
    ):
        raise ValueError("Invalid mixed calibration or cutoff")
    reference = plan["reference"]
    cases = matrix("mixed")
    selected = [case.ordinal for case in cases if str(case.ordinal) in reference]
    if len(selected) != len(cases):
        check_selection(cases, selected)
    if (
        len(selected) != len(reference)
        or any(len(reference[str(i)]) != cases[i - 1].output_tokens for i in selected)
        or plan["retained_tokens"] != sum(map(len, reference.values()))
    ):
        raise ValueError("Invalid mixed reference coverage")
    if kl:
        pilots = plan["pilot_kl"]
        if pilots is None:
            validate_kl_limits(plan.get("kl_limits"))
        elif (not isinstance(pilots, list) or len(pilots) != len(overlaps)
              or not same_json(_pilot_limits(pilots), plan["kl_limits"])):
            raise ValueError("Mixed KL limits differ from calibration evidence")
        return kl_reference(reference)
    prefixes = plan["prefixes"]
    if (
        prefixes.keys() != reference.keys()
        or plan["stable_tokens"] != sum(map(len, prefixes.values()))
    ):
        raise ValueError("Invalid mixed prefix coverage")
    for i in selected:
        base, prefix = reference[str(i)], prefixes[str(i)]
        if prefix != [step[0] for step in base[: len(prefix)]]:
            raise ValueError("Invalid stable prefix")
        for chosen, ids in base:
            if len(ids) != 5 or len(set(map(_token, ids))) != 5 or _token(chosen) not in ids:
                raise ValueError("Invalid mixed reference")
    if "pilot_binding" in plan:
        expected = _common_prefixes(
            _tokens(reference), plan.get("pilot_first_difference"), len(overlaps)
        )
        if "prefix_confirmation" in plan:
            confirmation = plan["prefix_confirmation"]
            service = confirmation.get("service_id")
            if (
                not isinstance(service, str) or not service.strip()
                or service == plan["pilot_binding"]["service_id"]
                or confirmation["original_steps"] != sum(map(len, expected.values()))
            ):
                raise ValueError("Invalid prefix confirmation")
            if adaptive(plan):
                median_ci.verify(confirmation["rates"], plan["policy"])
            elif len(confirmation["rates"]) != plan["sampling"]["repetitions"]:
                raise ValueError("Wrong prefix confirmation count")
            expected = _common_prefixes(
                expected, confirmation["first_difference"], len(confirmation["rates"])
            )
        if prefixes != expected:
            raise ValueError("Stable prefixes differ from calibration evidence")
    return reference


def adaptive(plan):
    return plan["policy"].get("ci_half_width_pct") is not None


def collect(plan, next_wave):
    """Drive a live task or a confirmation boot with the frozen stopping rule."""
    policy = plan["policy"]
    docs, rates = [], []
    for i in range(1, plan["sampling"]["repetitions"] + 1):
        doc = next_wave(i)
        docs.append(doc)
        if adaptive(plan):
            rates.append(doc["scenarios"]["mixed"][GEOMEAN_RATE])
            if median_ci.interval(rates, policy["ci_half_width_pct"])["converged"]:
                break
    if adaptive(plan):
        median_ci.verify(rates, policy)
    return docs


def review(plan, waves, *, workload_sha256):
    """Check an offline calibration against the original workload file."""
    if (
        not isinstance(workload_sha256, str)
        or not re.fullmatch("[a-f0-9]{64}", workload_sha256)
        or workload_sha256 != plan.get("workload_sha256")
    ):
        raise ValueError("Mixed workload changed")
    return review_window(plan, waves)


def _review_kl(reference, samples, comparisons, limits):
    waves = [_wave_kl(reference, sample, c["compared"])
             for sample, c in zip(samples, comparisons, strict=True)]
    missing = sum(w["missing"] for w in waves)
    count = sum(sum(c["compared"].values()) for c in comparisons)
    average = None if missing else mean(w["mean"] for w in waves)
    peak = None if missing else max(w["max"] for w in waves)
    return {
        "compared": count - missing,
        "missing": missing,
        "mean": average,
        "max": peak,
        "limits": limits,
        "passed": (limits is not None and not missing
                   and average <= limits["mean"] and peak <= limits["max"]),
    }


def review_window(plan, waves):
    """Use a fixed baseline. Neither the selected requests nor the cutoff may adapt."""
    reference = validate_plan(plan)
    if not waves or (not adaptive(plan) and len(waves) != plan["sampling"]["repetitions"]):
        raise ValueError("Wrong mixed repetition count")
    kl = plan["schema"] == KL_SCHEMA
    ids, samples, excess, rates = set(), [], [], []
    for doc in waves:
        rate, sample, errors = _wave(
            doc, ids, waves[0]["binding"], plan["workload"], allow_extra=kl
        )
        samples.append(sample)
        excess.append(errors)
        rates.append(rate)
    report = review_outputs(plan, reference, samples, excess, kl=kl)
    if not kl:
        add_prefix_review(report, plan["prefixes"], samples)
    return {
        "rates": rates,
        "median": median(rates),
        **({"median_ci": median_ci.verify(rates, plan["policy"])} if adaptive(plan) else {}),
        "spread_pct": _spread(rates),
        **report,
    }


def review_outputs(plan, reference, samples, excess, *, kl):
    comparisons = [_compare(reference, sample, track_divergence=kl) for sample in samples]
    below = [i for i, c in enumerate(comparisons, 1) if c["overlap"] < plan["threshold"]]
    alert = 2 * len(below) >= len(samples)
    report = {
        "threshold": plan["threshold"],
        "comparisons": comparisons,
        "below_threshold": below,
        "top5_alert": alert,
        "mass_excess_steps": excess,
    }
    if kl:
        # Identical Top-5 sets can hide a different choice or shifted probability mass.
        changed = any(c["diverged"] or not c["logprobs_match"] for c in comparisons)
        result = None
        if alert or changed or any(excess):
            result = _review_kl(reference, samples, comparisons, plan["kl_limits"])
        report.update(kl=result, review_required=result is not None and not result["passed"])
    else:
        report["review_required"] = alert
    return report


def add_prefix_review(report, prefixes, samples):
    """Preserve the independent prefix gate for frozen legacy plans."""
    prefix = review_prefixes(prefixes, [_tokens(s) for s in samples])
    report.update(prefix=prefix, review_required=bool(
        report.get("review_required") or prefix["alerts"] or prefix["missing"]
    ))


def confirm_prefixes(plan, waves, *, pilot_binding, workload_sha256):
    """Intersect legacy prefixes with a separate baseline boot before freezing."""
    if plan["schema"] == KL_SCHEMA:
        raise ValueError("KL calibration does not use prefix confirmation")
    if "prefix_confirmation" in plan:
        raise ValueError("Mixed prefixes already confirmed")
    if not same_json(_baseline_binding(pilot_binding), plan.get("pilot_binding")):
        raise ValueError("Mixed pilot identity changed")
    service = _independent_service(plan, waves[0].get("binding") if waves else None)
    report = review(plan, waves, workload_sha256=workload_sha256)
    if report["top5_alert"] or (
        not adaptive(plan) and report["spread_pct"] > plan["policy"]["spread_pct"]
    ):
        raise ValueError("INCONCLUSIVE: unstable prefix confirmation baseline")
    prefixes = _common_prefixes(plan["prefixes"], report["prefix"]["first_difference"], len(waves))
    return {
        **plan,
        "prefixes": prefixes,
        "stable_tokens": sum(map(len, prefixes.values())),
        "prefix_confirmation": {
            "service_id": service,
            "original_steps": plan["stable_tokens"],
            "rates": report["rates"],
            "first_difference": report["prefix"]["first_difference"],
        },
    }
