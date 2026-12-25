"""Calibrate a mixed S4 task before freezing it and review complete service windows."""

import math
import re
from copy import deepcopy
from dataclasses import asdict, dataclass
from statistics import mean, median

from ..records.service_io import finite_number, same_json
from . import median_ci
from ._s4_matrix import GEOMEAN_RATE, check_selection, geomean_rate, matrix


@dataclass(frozen=True)
class Policy:
    """Percentage points for CI precision. None replays the original fixed-window policy."""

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

    @property
    def schema(self):
        return "mixed-baseline/v1" if self.ci_half_width_pct is None else "mixed-baseline/v2"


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


def _prediction(step):
    chosen, top = step
    if not isinstance(top, list) or len(top) != 5:
        raise ValueError("Expected five raw predictions")
    scores = {_token(i): score for i, score in top}
    if (
        len(scores) != 5
        or not all(finite_number(x) and x <= 0 for x in scores.values())
        or scores.get(_token(chosen)) != max(scores.values())
    ):
        raise ValueError("Invalid or non-greedy mixed top-5")
    excess = math.fsum(math.exp(x) for x in scores.values()) > 1 + 1e-6
    return [chosen, sorted(scores)], excess


def _wave(document, ids, binding, workload):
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
            steps, errors = zip(*map(_prediction, row["sample"]), strict=True)
            samples[str(case.ordinal)] = list(steps)
            excess += sum(errors)
    if len(samples) != len(cases):
        check_selection(cases, list(map(int, samples)))
    return rate, samples, excess


def _compare(reference, wave):
    if wave.keys() != reference.keys():
        raise ValueError("Mixed request selection changed")
    scores, lengths = {}, {}
    for key, base in reference.items():
        hits = []
        for (a, left), (b, right) in zip(base, wave[key], strict=True):
            hits.append(len(set(left).intersection(right)) / 5)
            if a != b:
                break
        scores[key], lengths[key] = mean(hits), len(hits)
    return {"overlap": mean(scores.values()), "by_request": scores, "compared": lengths}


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


def calibrate(next_wave, *, workload_sha256, policy=Policy(), accuracy_first=False):
    """After priming and optional QA, collect pilots until a schedule can be frozen."""
    if (
        not isinstance(workload_sha256, str)
        or not re.fullmatch("[a-f0-9]{64}", workload_sha256)
        or type(accuracy_first) is not bool
    ):
        raise ValueError("Invalid mixed calibration inputs")
    ids, waves, rates, excess = set(), [], [], []
    for i in range(1, policy.max_pilots + 1):
        doc = next_wave(i)
        if i == 1:
            binding = deepcopy(doc["binding"])
            pilot_binding = _baseline_binding(binding)
            workload = doc["scenarios"]["mixed"]["workload"]
        rate, sample, errors = _wave(doc, ids, binding, workload)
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

    stable = waves[schedule.get("first_stable_pilot", 1) - 1 :]
    reference = stable[0]
    overlaps = [_compare(reference, wave)["overlap"] for wave in stable[1:]]
    average = mean(overlaps)
    if average <= 0:
        raise ValueError("INCONCLUSIVE: no baseline top-5 agreement")
    anchor = _tokens(reference)
    evidence = review_prefixes(anchor, [_tokens(w) for w in stable[1:]])["first_difference"]
    prefixes = _common_prefixes(anchor, evidence, len(overlaps))
    return {
        "schema": policy.schema,
        "pilot_binding": pilot_binding,
        "pilot_first_difference": evidence,
        "workload": workload,
        "workload_sha256": workload_sha256,
        "accuracy_first": accuracy_first,
        "policy": policy.frozen(),
        **schedule,
        "pilot_rates": rates,
        "mass_excess_steps": excess,
        "reference": reference,
        "prefixes": prefixes,
        "stable_tokens": sum(map(len, prefixes.values())),
        "retained_tokens": sum(map(len, reference.values())),
        "overlaps": overlaps,
        "mean_overlap": average,
        "threshold": average * policy.top5_coefficient,
    }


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
    """Check the original stopping point, schedule and retained calibration evidence."""
    if "pilot_binding" in plan or "pilot_first_difference" in plan:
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
    if (
        plan["schema"] != policy.schema
        or policy.frozen() != plan["policy"]
        or not schedule
        or any(_schedule(rates[:i], policy, qa) for i in range(6, len(rates)))
        or any(plan[k] != v for k, v in schedule.items())
        or len(overlaps) != len(rates) - schedule.get("first_stable_pilot", 1)
        or not all(finite_number(x) and 0 <= x <= 1 for x in overlaps)
        or plan["mean_overlap"] != mean(overlaps)
        or not plan["mean_overlap"] > 0
        or plan["threshold"] != plan["mean_overlap"] * policy.top5_coefficient
    ):
        raise ValueError("Invalid mixed calibration or cutoff")
    reference, prefixes = plan["reference"], plan["prefixes"]
    cases = matrix("mixed")
    selected = [case.ordinal for case in cases if str(case.ordinal) in reference]
    if len(selected) != len(cases):
        check_selection(cases, selected)
    if (
        len(selected) != len(reference)
        or prefixes.keys() != reference.keys()
        or plan["stable_tokens"] != sum(map(len, prefixes.values()))
        or plan["retained_tokens"] != sum(map(len, reference.values()))
    ):
        raise ValueError("Invalid mixed prefix coverage")
    for i in selected:
        base, prefix = reference[str(i)], prefixes[str(i)]
        if len(base) != cases[i - 1].output_tokens or prefix != [
            step[0] for step in base[: len(prefix)]
        ]:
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


def review_window(plan, waves):
    """Use a fixed baseline. Neither the selected requests nor the cutoff may adapt."""
    validate_plan(plan)
    if not waves or (not adaptive(plan) and len(waves) != plan["sampling"]["repetitions"]):
        raise ValueError("Wrong mixed repetition count")
    reference = plan["reference"]
    ids, comparisons, outputs, excess, rates = set(), [], [], [], []
    for doc in waves:
        rate, sample, errors = _wave(doc, ids, waves[0]["binding"], plan["workload"])
        comparisons.append(_compare(reference, sample))
        outputs.append(_tokens(sample))
        excess.append(errors)
        rates.append(rate)
    prefix = review_prefixes(plan["prefixes"], outputs)
    below = [i for i, c in enumerate(comparisons, 1) if c["overlap"] < plan["threshold"]]
    alert = 2 * len(below) >= len(waves)
    return {
        "rates": rates,
        "median": median(rates),
        **({"median_ci": median_ci.verify(rates, plan["policy"])} if adaptive(plan) else {}),
        "spread_pct": _spread(rates),
        "threshold": plan["threshold"],
        "comparisons": comparisons,
        "below_threshold": below,
        "top5_alert": alert,
        "mass_excess_steps": excess,
        "prefix": prefix,
        "review_required": bool(alert or prefix["alerts"] or prefix["missing"]),
    }


def confirm_prefixes(plan, waves, *, pilot_binding, workload_sha256):
    """Optionally intersect prefixes with a separate baseline boot before freezing."""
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
