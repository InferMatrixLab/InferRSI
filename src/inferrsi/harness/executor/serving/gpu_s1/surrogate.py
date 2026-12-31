"""Adaptive GenZ device costs for the continuous-batching simulator."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import Counter
from itertools import pairwise
from time import monotonic
from typing import TYPE_CHECKING, Any

from .contracts import StepCost, StepSpec

if TYPE_CHECKING:
    from .genz_adapter import GenZStepBackend

# Decode is measured without capture padding so that changing capture policies
# can reuse the same device table. The lookup applies the selected width.
_HOLDOUTS = {
    "small_prefill": StepSpec("prefill", (31,)),
    "prefill": StepSpec("prefill", (320,)),
    "long_prefill": StepSpec("prefill", (3072, 640), prefix=512),
    "mix": StepSpec(
        "mix", prefill_tokens=(92, 17), prefill_prefixes=(256, 0), decode_contexts=(192, 2048)
    ),
    "decode": StepSpec("mix", decode_contexts=(32, 256, 1024, 1536, 3072)),
}


def _native_intervals(validation):
    # Opposite signed errors of magnitude e produce a ratio error of 2e/(1-e).
    # Solve that bound for e rather than rounding the half-budget to 0.0025.
    limit = 0.005 / (2 + 0.005)
    return [name for name, ratio in validation.items() if abs(ratio - 1) >= limit]


def causal_pairs(q: int, kv: int) -> int:
    """Count visible query-key pairs, including the diagonal and all cached keys."""
    return q * kv - q * (q - 1) // 2


def _attention(df, layers):
    """Fit GenZ's rectangular C(q,k) ∝ qk and M(q,k) = aq + bk + cqk before masking."""
    ops = [
        (float(c), float(m))
        for op, c, m in zip(df["Op Type"], df["Compute time (msec)"], df["Memory time (msec)"])
        if op in ("Logit", "Attend")
    ]
    pairs = [tuple((a + b) * layers for a, b in zip(x, y)) for x, y in zip(ops[::2], ops[1::2])]
    (c, m11), (_, m12), (_, m22), (dc, d1), (_, d2) = pairs[:5]
    cross = m22 / 2 - m11
    return c, 2 * m11 - m12, m12 - m11 - cross, cross, dc, 2 * d1 - d2, d2 - d1


def _profile(df, loads):
    """Separate affine GEMMs from the discontinuous expert-load partition."""
    dense, routed = [], []
    comm = embedding = 0.0
    mult = 1
    in_experts = False
    rows = zip(
        *(
            df[k].tolist()
            for k in (
                "Op Type",
                "Layer Name",
                "Dimension",
                "Compute time (msec)",
                "Memory time (msec)",
                "Communication time (msec)",
                "Input_a (MB)",
                "Input_w (MB)",
                "Output (MB)",
            )
        )
    )
    for op, name, dim, c, m, k, a, w, o in rows:
        if op == "Repeat":
            mult *= int(dim)
        elif op == "EndRepeat":
            mult //= int(dim)
        elif op == "Sync":
            if name == "Emb_AR":
                embedding = float(k)
            else:
                comm += float(k) * mult
        elif op == "GEMM" and name != "embeddings":
            if in_experts and name in ("up+gate", "down"):
                # At the aligned probe all local experts receive the same load.
                # One activation is shared by the expert group, the other scales
                # with its cardinality. Both are linear in tokens per expert.
                count, load = loads
                c, m, a, w, o = map(float, (c, m, a, w, o))
                scale = mult * m / (a + w + o)
                shared, private = (a, o) if name == "up+gate" else (o, a)
                routed.append(
                    (
                        mult * c / (count * load),
                        scale * w / count,
                        scale * shared / load,
                        scale * private / (count * load),
                        mult,
                    )
                )
                in_experts = name != "down"
            else:
                dense.append((float(c) * mult, float(m) * mult))
                in_experts = name == "Gate"
    return dense, routed, comm, embedding


def _roofline_grid(samples):
    """Intersect per-operator affine costs before summing to preserve both sides of each ridge."""
    rows = {}
    for lo, hi in pairwise(samples):
        d1, _, k1, _ = samples[lo]
        d2, _, k2, _ = samples[hi]
        # The first complete MoE routing period may exceed a one-token batch.
        left = lo if rows else 1
        points = {left, lo, hi}
        for (c1, m1), (c2, m2) in zip(d1, d2, strict=True):
            change = (c2 - m2) - (c1 - m1)
            if change:
                root = lo - (c1 - m1) * (hi - lo) / change
                if left <= root <= hi:
                    points.update((math.floor(root), math.ceil(root)))
        for n in sorted(points):
            f = (n - lo) / (hi - lo)
            c = m = 0.0
            for (c1, m1), (c2, m2) in zip(d1, d2, strict=True):
                ct, mt = c1 + f * (c2 - c1), m1 + f * (m2 - m1)
                if ct >= mt:
                    c += ct
                else:
                    m += mt
            rows[n] = (c, m, k1 + f * (k2 - k1))
    return list(rows), list(rows.values())


def _kind(prefill, decode, n):
    if decode:
        return "mix" if prefill else "decode"
    if n <= 64:
        return "small_prefill"
    return "prefill" if n <= 512 else "long_prefill"


class AdaptiveStepSurrogate:
    """Interpolate between roofline crossings, retaining the integer MoE routing law."""

    def __init__(self, backend: GenZStepBackend, *, deadline: float | None = None):
        from .genz_adapter import genz_import_seconds

        start = monotonic()
        imported = genz_import_seconds()
        self.backend = backend
        self.deadline = deadline
        self._counts = Counter()
        self._calls = 0
        self._low = False
        self._fallback = {}
        self._table = backend._disk()["surrogates"].get(backend._dep_key)
        self._hit = self._table is not None
        if not self._hit:
            self._table = self._build()
            self._validate()
        # Re-evaluate persisted holdout ratios when the error budget changes.
        self._table["fallback"] = _native_intervals(self._table["validation"])
        if not self._hit and not self._low:
            backend._store("surrogates", backend._dep_key, self._table)
        self._import_seconds = genz_import_seconds() - imported
        self._elapsed = monotonic() - start - self._import_seconds

    @staticmethod
    def requires_replay(stats: dict[str, Any]) -> bool:
        """Reject rectangular attention costs and skipped native intervals."""
        if stats.get("prefill_attention") != "causal" or not stats.get("validation"):
            return True
        resolved = stats.get("native_intervals", ())
        return any(name not in resolved for name in _native_intervals(stats["validation"]))

    def reset_frequencies(self) -> None:
        """Exclude calibration replays from the step frequencies of a scored trajectory."""
        self._counts.clear()

    def _probe(self, step):
        if self.deadline is not None and monotonic() >= self.deadline:
            self._low = True
            raise TimeoutError("GenZ surrogate budget exhausted")
        self._calls += 1
        return self.backend._run_genz_df(step)

    def _build(self):
        model = self.backend.model
        experts = max(1, model.num_experts)
        unit = experts // math.gcd(experts, self.backend.routes_per_token)
        end = max(4096, model.max_position_embeddings)
        samples = {}
        sizes = [unit, 2 * unit]
        n = 8 * unit
        while n < end:
            sizes.append(n)
            n *= 8
        sizes.append(math.ceil(end / unit) * unit)
        for n in sizes:
            df, _ = self._probe(StepSpec("prefill", (n,)))
            loads = self.backend.expert_loads(n)[1] if experts > 1 else None
            samples[n] = _profile(df, loads)
            if n == unit:
                kernels = self.backend._aggregate(df, n, 0)["total_kernels"]
        widths, costs = _roofline_grid(samples)
        _, routed, _, emb1 = samples[unit]
        emb2 = samples[2 * unit][-1]
        probe = StepSpec(
            "mix", prefill_tokens=(1, 1, 2), prefill_prefixes=(0, 1, 0), decode_contexts=(1, 2)
        )
        df, _ = self._probe(probe)
        return {
            "widths": widths,
            "costs": costs,
            "experts": routed,
            "kernels": kernels,
            "embedding": (2 * emb1 - emb2, (emb2 - emb1) / unit),
            "attention": _attention(df, model.num_hidden_layers),
            "validation": {},
        }

    def _estimate(self, width, active, prefill, decode):
        table = self._table
        tokens = width or active
        xs, ys = table["widths"], table["costs"]
        i = min(len(xs) - 1, max(1, bisect_left(xs, tokens)))
        f = (tokens - xs[i - 1]) / (xs[i] - xs[i - 1])
        c, m, k = (a + f * (b - a) for a, b in zip(ys[i - 1], ys[i]))
        kernels = table["kernels"]
        if table["experts"]:
            groups = self.backend.expert_loads(tokens)
            for cost, weights, shared, private, mult in table["experts"]:
                kernels -= mult
                for count, load in groups:
                    if count and load:
                        kernels += mult
                        ct = cost * count * load
                        mt = weights * count + (shared + private * count) * load
                        if ct >= mt:
                            c += ct
                        else:
                            m += mt
        base, slope = table["embedding"]
        if prefill:
            k += base + slope * (active - len(decode))
        elif base or slope:
            kernels -= 1
        ac, aq, ak, cross, dc, d0, d1 = table["attention"]
        for prefix, q in prefill:
            kv = prefix + q
            pairs = causal_pairs(q, kv)
            ct, mt = ac * pairs, aq * q + ak * kv + cross * pairs
            if ct >= mt:
                c += ct
            else:
                m += mt
        for kv in decode:
            ct, mt = dc * kv, d0 + d1 * kv
            if ct >= mt:
                c += ct
            else:
                m += mt
        prior, launches = self.backend.hardware.launch_cost(kernels, bool(width))
        return StepCost(c, m, k, prior, bool(width), tokens - active, launches)

    def _validate(self):
        for name, step in _HOLDOUTS.items():
            try:
                df, n = self._probe(step)
            except TimeoutError:
                break
            raw = self.backend._aggregate(df, n, 0)
            pre, dec, _ = self.backend._step_to_genz_workload(step)
            guess = self._estimate(0, n, pre, dec)
            actual = raw["compute_ms"] + raw["memory_ms"] + raw["comm_ms"]
            ratio = (guess.compute_ms + guess.memory_ms + guess.comm_ms) / actual
            self._table["validation"][name] = ratio

    def __call__(self, step: StepSpec) -> StepCost:
        pre, dec, n = self.backend._step_to_genz_workload(step)
        width = self.backend.capture_width(step)
        kind = _kind(pre, dec, n)
        self._counts[kind] += 1
        if kind in self._table["fallback"] or (width or n) > self._table["widths"][-1]:
            if step in self._fallback:
                return self._fallback[step]
            if self.deadline is None or monotonic() < self.deadline:
                previous = self.backend.native_calls
                row = self.backend.predict_raw_step(step)
                self._calls += self.backend.native_calls - previous
                result = StepCost.from_raw(row)
                self._fallback[step] = result
                return result
            self._low = True
        return self._estimate(width, n, pre, dec)

    @property
    def stats(self) -> dict[str, Any]:
        checks = self._table["validation"]
        # Preserve the failed holdout ratios for inspection. Only intervals
        # resolved by native lookup have zero error in the scored trajectory.
        resolved = [] if self._low else self._table["fallback"]
        weights = self._counts or dict.fromkeys(checks, 1)
        count = sum(weights.get(k, 0) for k in checks)
        error = sum(
            abs(ratio - 1) * weights.get(k, 0) for k, ratio in checks.items() if k not in resolved
        )
        return {
            "prefill_attention": "causal",
            "weighted_error": error / count if count else None,
            "validation": checks,
            "frequencies": dict(weights),
            "native_calls": self._calls,
            "cache_hit": self._hit,
            "low_surrogate_confidence": self._low,
            "import_seconds": self._import_seconds,
            "cache_seconds": self._elapsed if self._hit else 0.0,
            "build_seconds": 0.0 if self._hit else self._elapsed,
            "native_intervals": resolved,
            "fallback_shapes": len(self._fallback),
        }

    def pair_error(self, parent_stats: dict[str, Any]) -> float | None:
        """Bound relative error of the candidate-to-parent device ratio on common holdouts."""

        def ratios(stats):
            return stats.get("validation", {}) | dict.fromkeys(
                stats.get("native_intervals", ()), 1.0
            )

        parent, checks = ratios(parent_stats), ratios(self.stats)
        common = parent.keys() & checks.keys()
        if not common:
            return None
        return max(abs(checks[k] / parent[k] - 1) for k in common)
