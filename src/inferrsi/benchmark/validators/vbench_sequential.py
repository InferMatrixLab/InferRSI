"""Conservative statistical adapter for classic VBench's original total score.

Only audited bounded count reducers may be sampled. All other dimensions are
measured completely first. Normalization extrema are never statistical bounds.
"""

import hashlib
import math
import random
from decimal import Decimal
from fractions import Fraction

from ..confidence_sequence import FiniteBettingCS, outward, rational
from . import vbench

# Audited research source: Vchitect/VBench@fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490.
# Hash normalized UTF-8 source (LF) to permit an ordinary Windows checkout.
# Unknown sources remain exact-only; these are provenance, not campaign pins.
COUNT_SOURCES = {
    "human_action": "4cee71a1e09e0b2f7e1a8126300c9250be19e3866f49004c8b69b4a5a15e8945",
    "object_class": "8d4c4a7feee52503e3d27f8aba0ed467cbc356ed75da2598367b572237e05db2",
    "multiple_objects": "fa5047aa560158f017e46dea3ae763ed083df08ece63e47f61a7ea4fc55be672",
    "scene": "f14c423710c812af2be953db619ed6e8b478acdc44f1df775815adfa30171965",
}
UTILS_SOURCE = "1bbccddfa5108bd4bf630f9b5176342c407511dea8bfe2bffa8141cb0957d064"


def source_hash(path):
    return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def configure(plan, upstream, *, risk_pct, batch_size):
    if not vbench.finite(risk_pct) or not 0 < risk_pct < 100:
        raise ValueError("Explicit whole-search risk percent in (0,100) required")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Positive sequential batch size required")
    utils = upstream / "vbench/utils.py"
    bounded = []
    if utils.is_file() and source_hash(utils) == UTILS_SOURCE:
        for dim, expected in COUNT_SOURCES.items():
            source = upstream / "vbench" / (dim + ".py")
            counts = vbench.expected_dimension_requests(plan, dim)
            if (source.is_file() and source_hash(source) == expected
                    and all(n == 1 for n in counts.values())):
                bounded.append(dim)
    plan["sequential"] = {"method": "finite-betting-v1", "risk_pct": risk_pct,
                          "batch_size": batch_size, "bounded_dimensions": sorted(bounded)}
    plan["statistical_risk"] = {"status": "allocated_per_attempt", "total_pct": risk_pct}


def layout(plan):
    bounded = plan["sequential"]["bounded_dimensions"]
    exact = [d for d in vbench.DIMENSIONS if d not in bounded]
    required = set().union(*(set(vbench.expected_dimension_requests(plan, d)) for d in exact))
    first = [r["id"] for r in plan["requests"] if r["id"] in required]
    rest = [r["id"] for r in plan["requests"] if r["id"] not in required]
    return exact, first, rest


def blocks(plan, order):
    exact, first, rest = layout(plan)
    if len(order) != len(rest) or set(order) != set(rest):
        raise ValueError("Sequential order is not a permutation of the remaining requests")
    # Complete the non-sampleable dimensions before observing a random prefix.
    groups = [first] if first else []
    size = plan["sequential"]["batch_size"]
    groups.extend(order[i:i + size] for i in range(0, len(order), size))
    result = []
    for ids in groups:
        dimensions = [d for d in vbench.DIMENSIONS
                      if set(ids) & set(vbench.expected_dimension_requests(plan, d))]
        result.append({"request_ids": ids, "dimensions": dimensions})
    return result


def count_value(dimension, row):
    if dimension == "human_action":
        count = row["cor_num_per_video"]
        if type(count) is not int or count not in (0, 1) or row["video_results"] != bool(count):
            raise ValueError("Invalid bounded human-action observation")
        return Fraction(count)
    count, frames = row["success_frame_count"], row["frame_count"]
    if (type(count) is not int or type(frames) is not int
            or frames != 16 or not 0 <= count <= frames
            or row["video_results"] != count / frames):
        raise ValueError("Bounded reducer requires its audited 16-frame count contract")
    return Fraction(count, frames)


def count_rows(plan, scores, ids_by_dimension):
    values = {}
    for dim in plan["sequential"]["bounded_dimensions"]:
        if dim not in scores:
            continue
        scalar, rows = scores[dim]
        ids = ids_by_dimension[dim]
        if len(ids) != len(set(ids)) or not rows:
            raise ValueError("Duplicated or empty bounded observations")
        result = {key: count_value(dim, row) for key, row in zip(ids, rows, strict=True)}
        if scalar != float(sum(result.values()) / len(result)):
            raise ValueError("Bounded reducer scalar differs from its sufficient statistics")
        values[dim] = result
    return values


def full_values(plan, directory):
    raw = vbench.read(directory / "steps/score/result.json")["dimensions"]
    ids = vbench.read(directory / "observations.json")["dimensions"]
    return raw, count_rows(plan, raw, ids)


class Decision:
    """Same frozen observations and decision engine for replay and online execution."""

    def __init__(self, plan, baseline_scores, baseline_values, order, allocation):
        self.plan, self.baseline = plan, baseline_scores
        self.base_values, self.order = baseline_values, order
        self.base_total = vbench.aggregate(plan, baseline_scores)["total"]
        if self.base_total <= 0:
            raise ValueError("Relative loss requires a positive baseline aggregate")
        exact, first, rest = layout(plan)
        self.exact = exact
        self.first = set(first)
        self.exact_scores = {}
        self.values = {d: {} for d in plan["sequential"]["bounded_dimensions"]}
        self.population = {d: [key for key in order if key in baseline_values[d]]
                           for d in self.values}
        active = sum(bool(ids) for ids in self.population.values())
        alpha = rational(allocation["alpha"])
        self.cs = {d: FiniteBettingCS(len(ids), alpha / active)
                   for d, ids in self.population.items() if ids}
        self.seen, self.prefix = set(), 0
        self.allocation = allocation

    def add(self, scope, scores, values):
        ids = scope["request_ids"]
        if self.seen & set(ids):
            raise ValueError("Sequential observations cannot be consumed twice")
        random_ids = [key for key in ids if key not in self.first]
        if random_ids != self.order[self.prefix:self.prefix + len(random_ids)]:
            raise ValueError("Only the frozen random-order contiguous prefix may be assessed")
        if self.first - (self.seen | set(ids)):
            raise ValueError("Incomplete mandatory exact stratum")
        self.seen.update(ids)
        self.prefix += len(random_ids)
        for dim in self.exact:
            if dim in scores:
                if dim in self.exact_scores:
                    raise ValueError("Exact-only dimension must be reduced once, completely")
                self.exact_scores[dim] = scores[dim]
        for dim, rows in values.items():
            self.values[dim].update(rows)
            for key in random_ids:
                if key in rows:
                    delta = self.base_values[dim][key] - rows[key]
                    self.cs[dim].append((delta + 1) / 2)

    def progress(self):
        """Report the consumed prefix without attempting interval inversion."""
        return {"planned": {"videos": len(self.plan["requests"]), "dimensions": 16},
                "completed": {"videos": len(self.seen), "dimensions": len(self.exact_scores)
                              + sum(len(self.values[d]) == len(self.base_values[d])
                                    for d in self.values)},
                "statistical_prefix": self.prefix,
                "generation_requests_saved": len(self.plan["requests"]) - len(self.seen)}

    def result(self):
        lower, upper, dimensions = {}, {}, {}
        for dim in vbench.DIMENSIONS:
            if dim in self.exact:
                value = self.exact_scores[dim][0]
                lower[dim] = upper[dim] = [value, []]
                continue
            base, observed = self.base_values[dim], self.values[dim]
            mandatory_delta = sum((base[k] - observed[k] for k in self.first if k in base),
                                  Fraction(0))
            population = self.population[dim]
            if population:
                lo, hi = self.cs[dim].interval()
                loss_lo = mandatory_delta + len(population) * (2 * lo - 1)
                loss_hi = mandatory_delta + len(population) * (2 * hi - 1)
            else:
                loss_lo = loss_hi = mandatory_delta
            base_sum = sum(base.values(), Fraction(0))
            dim_lo, dim_hi = (base_sum - loss_hi) / len(base), (base_sum - loss_lo) / len(base)
            # Intersect the interval with the *proved* count range, never clamp
            # a scorer output or substitute normalization constants as bounds.
            dim_lo, dim_hi = max(Fraction(0), dim_lo), min(Fraction(1), dim_hi)
            if dim_lo > dim_hi:
                raise ValueError("Empty confidence sequence after bounded count intersection")
            lower[dim] = [outward(dim_lo, -math.inf), []]
            upper[dim] = [outward(dim_hi, math.inf), []]
            dimensions[dim] = {"candidate_interval": [lower[dim][0], upper[dim][0]],
                               "observed": len(observed), "population": len(base)}
        # Positive normalization/group weights make the original floating-point
        # aggregate monotone. Outward dimension endpoints bracket its full result.
        total_lo = vbench.aggregate(self.plan, lower)["total"]
        total_hi = vbench.aggregate(self.plan, upper)["total"]
        baseline = Decimal(str(self.base_total))
        lo = (baseline - Decimal(str(total_hi))) / baseline * 100
        hi = (baseline - Decimal(str(total_lo))) / baseline * 100
        gate = Decimal(str(self.plan["max_loss_pct"]))
        verdict = "PASS" if hi <= gate else "FAIL" if lo > gate else "INCONCLUSIVE"
        return {"verdict": verdict, "quality_passed": {"PASS": True, "FAIL": False}.get(verdict),
                "assessment_basis": "finite_population_confidence_sequence",
                "relative_loss_interval_pct": [outward(Fraction(lo), -math.inf),
                                                outward(Fraction(hi), math.inf)],
                "max_loss_pct": self.plan["max_loss_pct"], "baseline_total": self.base_total,
                "candidate_total_interval": [total_lo, total_hi], "dimensions": dimensions,
                **self.progress(),
                "statistical_risk": self.allocation}


def replay(plan, baseline_dir, candidate_dir, baseline_identity, candidate_identity,
           *, repetitions, order_seed, alpha):
    """Read full retained results, then simulate inspection of randomized prefixes.

    Reports empirical agreement/coverage, not proof of universal calibration or
    actual generation savings. These permutations spend no online risk budget.
    """
    if type(repetitions) is not int or repetitions < 1 or type(order_seed) is not int:
        raise ValueError("Positive replay count and explicit integer order seed required")
    if "sequential" not in plan or not 0 < rational(alpha) < 1:
        raise ValueError("Replay requires a sequential-enabled protocol and alpha in (0,1)")
    if vbench.read(candidate_dir / "completed.json").get("mode") == "sequential":
        raise ValueError("Replay requires complete results; collect a new --full-target attempt")
    full = vbench.assess(plan, baseline_dir, candidate_dir, baseline_identity, candidate_identity)
    if full["verdict"] == "INCONCLUSIVE":
        raise ValueError("Replay requires valid complete baseline and candidate evidence")
    base, base_values = full_values(plan, baseline_dir)
    candidate, candidate_values = full_values(plan, candidate_dir)
    _, _, remaining = layout(plan)
    rng, runs = random.Random(order_seed), []
    for _ in range(repetitions):
        order = remaining.copy()
        rng.shuffle(order)
        engine = Decision(plan, base, base_values, order, {"alpha": str(rational(alpha)),
                                                       "status": "offline_replay_only"})
        covered, first_decision, diagnostic = True, None, None
        for scope in blocks(plan, order):
            ids = set(scope["request_ids"])
            scores = {d: candidate[d] for d in scope["dimensions"]}
            values = {d: {k: v for k, v in rows.items() if k in ids}
                      for d, rows in candidate_values.items() if d in scores}
            engine.add(scope, scores, values)
            if len(engine.seen) == len(plan["requests"]):
                # Online execution skips the final batch's interval inversion:
                # all media exist, so the original complete scorer is the oracle.
                result = {**full, **engine.progress()}
                break
            try:
                result = engine.result()
            except ValueError as error:
                if "confidence sequence" not in str(error).lower():
                    raise
                # Noncoverage must remain visible in replay, including an empty
                # set. The online path treats it as INCONCLUSIVE, not acceptance.
                covered, diagnostic = False, str(error)
                result = {"verdict": "INCONCLUSIVE", "quality_passed": None, **engine.progress()}
                break
            lo, hi = result["relative_loss_interval_pct"]
            covered &= lo <= full["relative_loss_pct"] <= hi
            if result["verdict"] != "INCONCLUSIVE" and first_decision is None:
                first_decision = result
        stop = first_decision or result
        # Exhaustion delegates to the exact full result, including threshold equality.
        if stop["generation_requests_saved"] == 0:
            stop = {**stop, "verdict": full["verdict"], "quality_passed": full["quality_passed"]}
        runs.append({"verdict": stop["verdict"], "observations": stop["completed"]["videos"],
                     "quality_passed": stop["quality_passed"],
                     "statistical_prefix": stop["statistical_prefix"],
                     "simulated_requests_saved": stop["generation_requests_saved"],
                     "all_inspected_prefixes_cover_full_loss": covered,
                     "agrees_with_full_result": stop["verdict"] == full["verdict"],
                     "diagnostic": diagnostic})
    return {"basis": "full_results_random_order_replay", "actual_generation_saved": 0,
            "target_sha256": vbench.digest(plan), "full_verdict": full["verdict"],
            "full_relative_loss_pct": full["relative_loss_pct"], "order_seed": order_seed,
            "alpha_per_replay": str(rational(alpha)), "runs": runs,
            "coverage_failures": sum(not r["all_inspected_prefixes_cover_full_loss"] for r in runs),
            "inconclusive_runs": sum(r["verdict"] == "INCONCLUSIVE" for r in runs),
            "decision_disagreements": sum(not r["agrees_with_full_result"] for r in runs)}
