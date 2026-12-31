"""Private GPU S1 calibration. Only settled measurements update the model."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import correlation, mean
from time import monotonic
from typing import Any

from ....records.atomic_json import atomic_write_json
from ...artifact_sandbox import read_regular
from .anchor_calibrator import _solve_linear_system, blend_hotspot_shares, reanchor_calibration
from .contracts import (
    SCHEMA_VERSION,
    AnchorSample,
    CalibrationProfile,
    DeploymentSpec,
    edit_scale,
    is_finite_number,
    is_nonnegative_finite,
    is_positive_finite,
)

ADAPTIVE_SCHEMA_VERSION = SCHEMA_VERSION

_EDIT_KEYS: tuple[str, ...] = (
    "launch",
    "clone",
    "copy_into",
    "contiguous",
    "split_norm",
    "split_silu",
    "item",
    "synchronize",
    "graph_break",
)
_EXEC_MODES: tuple[str, ...] = ("prefill", "eager_decode", "graph_decode", "mixed")

# Microseconds per layer, except graph breaks which are per step.
_DEFAULT_EDIT_PRIOR_US: dict[str, dict[str, float]] = {
    "prefill": {
        "launch": 8.0,
        "clone": 20.0,
        "copy_into": 22.0,
        "contiguous": 10.0,
        "split_norm": 24.0,
        "split_silu": 26.0,
        "item": 45.0,
        "synchronize": 35.0,
        "graph_break": 120.0,
    },
    "eager_decode": {
        "launch": 7.5,
        "clone": 20.0,
        "copy_into": 22.0,
        "contiguous": 10.0,
        "split_norm": 22.0,
        "split_silu": 24.0,
        "item": 45.0,
        "synchronize": 35.0,
        "graph_break": 120.0,
    },
    "graph_decode": {
        "launch": 1.2,
        "clone": 2.0,
        "copy_into": 2.2,
        "contiguous": 0.5,
        "split_norm": 2.0,
        "split_silu": 2.5,
        "item": 45.0,
        "synchronize": 35.0,
        "graph_break": 120.0,
    },
    "mixed": {
        "launch": 6.0,
        "clone": 15.0,
        "copy_into": 16.0,
        "contiguous": 8.0,
        "split_norm": 18.0,
        "split_silu": 20.0,
        "item": 45.0,
        "synchronize": 35.0,
        "graph_break": 120.0,
    },
}


class OnlineMicroCostRLS:
    """Mode-partitioned Bayesian Recursive Least Squares for per-edit net latency costs.

    Learns per-edit net microsecond costs ``c_k`` (per step for graph breaks,
    per layer otherwise) directly from observed
    parent->candidate latency deltas during RSI, starting from physical priors or
    any pre-measured ``incremental_costs_us`` profile.
    """

    def __init__(
        self,
        *,
        forgetting: float = 0.94,
        obs_noise_ms: float = 0.12,
    ) -> None:
        self.forgetting = float(forgetting)
        self.obs_noise_ms = float(obs_noise_ms)
        if not 0 < self.forgetting <= 1 or not is_positive_finite(self.obs_noise_ms):
            raise ValueError("Invalid RLS parameters")
        self._modes: dict[str, dict[str, Any]] = {}
        for mode in _EXEC_MODES:
            self._modes[mode] = self._init_mode_state(mode)

    def _init_mode_state(
        self,
        mode: str,
        prior_us: dict[str, float] | None = None,
        tight_prior: bool = False,
    ) -> dict[str, Any]:
        defaults = _DEFAULT_EDIT_PRIOR_US.get(mode, _DEFAULT_EDIT_PRIOR_US["mixed"])
        d = len(_EDIT_KEYS)
        mu0: list[float] = []
        p_mat = [[0.0] * d for _ in range(d)]
        for i, key in enumerate(_EDIT_KEYS):
            val = float(prior_us[key]) if (prior_us and key in prior_us) else float(defaults[key])
            val = max(0.0, val)
            mu0.append(val)
            if tight_prior and prior_us and key in prior_us:
                std0 = max(0.5, 0.15 * val)
            else:
                std0 = max(4.0, 0.75 * max(val, 2.0))
            p_mat[i][i] = std0 * std0
        return {
            "mu": list(mu0),
            "cov": p_mat,
            "prior_var": [p_mat[i][i] for i in range(d)],
            "updates": 0,
            "key_updates": {k: 0 for k in _EDIT_KEYS},
        }

    def seed_from_calibration(self, profile: CalibrationProfile) -> None:
        """Optionally tighten RLS priors using pre-measured ``incremental_costs_us``."""
        if not profile.incremental_costs_us:
            return
        for mode, rows in profile.incremental_costs_us.items():
            if mode not in self._modes or not rows:
                continue
            merged: dict[str, float] = {}
            for key in _EDIT_KEYS:
                vals = [float(r[key]) for r in rows if key in r and is_nonnegative_finite(r[key])]
                if vals:
                    vals.sort()
                    merged[key] = vals[len(vals) // 2]
            if merged and self._modes[mode]["updates"] == 0:
                self._modes[mode] = self._init_mode_state(mode, prior_us=merged, tight_prior=True)

    @staticmethod
    def build_exposure_vector(*, layer_edits, overlay=None, num_layers):
        counts = layer_edits or (overlay.measured_edits() if overlay else {})
        return [counts.get(k, 0) * edit_scale(k, num_layers) for k in _EDIT_KEYS]

    def predict(self, *, exec_mode, phys_delta, parent_ms, exposure):
        st = self._modes[exec_mode]
        if not any(exposure) or not is_positive_finite(parent_ms):
            return phys_delta, 0.0, 0
        # Only complete edits enter the filter. Every target is an absolute cost per step.
        cost = sum(x * y for x, y in zip(exposure, st["mu"]))
        variance = sum(
            x * y * st["cov"][i][j] for i, x in enumerate(exposure) for j, y in enumerate(exposure)
        )
        count = min(st["key_updates"][k] for k, x in zip(_EDIT_KEYS, exposure) if x)
        rls = cost / parent_ms
        sigma = math.sqrt(max(0, variance)) / parent_ms
        if not math.isfinite(rls) or not math.isfinite(sigma):
            return phys_delta, 0.0, 0
        return rls, sigma, count

    def update(self, *, exec_mode, actual_delta, parent_ms, exposure, weight=1.0):
        if not (
            any(exposure)
            and is_positive_finite(parent_ms)
            and is_finite_number(actual_delta)
            and is_positive_finite(weight)
        ):
            return False
        st = self._modes[exec_mode]
        # Forget toward the diagonal prior by convex combination. Clipping just
        # the diagonal of a covariance destroys positive semidefiniteness.
        n = range(len(_EDIT_KEYS))
        f = self.forgetting
        cov = [
            [f * st["cov"][i][j] + ((1 - f) * st["prior_var"][i] if i == j else 0) for j in n]
            for i in n
        ]
        pe = [sum(cov[i][j] * exposure[j] for j in n) for i in n]
        noise = max(self.obs_noise_ms, 0.015 * parent_ms) ** 2 / weight
        denom = noise + sum(exposure[i] * pe[i] for i in n)
        if not is_positive_finite(denom):
            return False
        gain = [v / denom for v in pe]
        innovation = actual_delta * parent_ms - sum(exposure[i] * st["mu"][i] for i in n)
        for i in n:
            st["mu"][i] = max(0, min(5000, st["mu"][i] + gain[i] * innovation))
            if exposure[i]:
                st["key_updates"][_EDIT_KEYS[i]] += 1
        # Joseph update (I-Kx) P (I-Kx)^T + K R K^T.
        left = [[cov[i][j] - gain[i] * pe[j] for j in n] for i in n]
        for i in n:
            dot = sum(left[i][k] * exposure[k] for k in n)
            for j in range(i + 1):
                value = left[i][j] + (gain[i] * noise - dot) * gain[j]
                st["cov"][i][j] = st["cov"][j][i] = value
        st["updates"] += 1
        return True

    def learned_costs_us(self):
        return {
            mode: {
                k: round(st["mu"][i], 4) for i, k in enumerate(_EDIT_KEYS) if st["key_updates"][k]
            }
            for mode, st in self._modes.items()
            if st["updates"]
        }

    def inflate_on_regime_shift(self):
        for st in self._modes.values():
            for i in range(len(_EDIT_KEYS)):
                st["cov"][i][i] += 0.25 * st["prior_var"][i]


def spearman_rho(xs, ys):
    if len(xs) < 2 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return None

    def ranks(values):
        positions = {}
        for i, val in enumerate(sorted(values)):
            positions.setdefault(val, []).append(i)
        return [mean(positions[val]) for val in values]

    return correlation(ranks(xs), ranks(ys))


@dataclass(frozen=True)
class AdaptivePrediction:
    relative_change: float
    phys_relative_change: float
    rls_relative_change: float
    uncertainty: float
    lower_bound: float
    upper_bound: float
    aci_quantile: float
    active_expert: str
    advice: str
    cost_features: tuple[float, ...] = ()

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class BoundAnchors:
    """The serving deployment is immutable even if calibration waits for a later round."""

    samples: list[AnchorSample]
    prefill: DeploymentSpec
    decode: DeploymentSpec | None = None


def _components(oracle, step):
    raw = oracle.predict_step_components(step)
    return {
        key: raw[key]
        for key in (
            "compute_ms",
            "memory_ms",
            "comm_ms",
            "overhead_ms",
            "active_tokens",
            "cuda_graph_hit",
        )
    }


class AdaptiveS1Engine:
    """Fit physical anchors and uncertainty, with optional standalone edit-cost learning."""

    def __init__(
        self,
        *,
        base_calibration=None,
        learn_residuals=True,
        noise=0.03,
        aci_alpha=0.05,
        aci_step=0.015,
        lcb_z=1.0,
        recency_decay=0.94,
        lineage_decay=0.85,
        epoch_decay=0.80,
    ):
        self.options = dict(
            noise=noise,
            aci_alpha=aci_alpha,
            aci_step=aci_step,
            lcb_z=lcb_z,
            recency_decay=recency_decay,
            lineage_decay=lineage_decay,
            epoch_decay=epoch_decay,
        )
        self.noise = noise
        self.live_calibration = self.baseline_calibration = base_calibration or CalibrationProfile()
        self.rls = OnlineMicroCostRLS() if learn_residuals else None
        if self.rls is not None:
            self.rls.seed_from_calibration(self.live_calibration)
        self.aci_quantile = noise
        self.active_expert = "physics_prior"
        self.round_counter = self.regime_epoch = 0
        self.lineage_head_id = None
        self._parents = {}
        self._anchors = []
        self._observations = {}
        self._previews = {}
        self.last_settlement = None
        self.des_state = {}

    def _anchor(
        self, oracle, attempt_id, anchors, hotspots, *, promoted=False, auto_eager_floor=True
    ):
        if hotspots:
            shares = blend_hotspot_shares(
                self.live_calibration.hotspot_shares if anchors else None,
                hotspots,
                0.80 if promoted else 0.25,
            )
            self.live_calibration = replace(self.live_calibration, hotspot_shares=shares)
        if not anchors or any(row["id"] == attempt_id for row in self._anchors):
            return
        if isinstance(anchors, BoundAnchors):
            for a in anchors.samples:
                dep = (
                    anchors.decode
                    if anchors.decode and a.step.phase == "decode"
                    else anchors.prefill
                )
                self._remember(attempt_id, a, deployment=dep.to_dict())
            return
        if oracle:
            for a in anchors:
                self._remember(attempt_id, a, components=_components(oracle, a.step))
            self._fit(oracle, auto_eager_floor)

    def _remember(self, attempt_id, anchor, **evidence):
        self._anchors.append(
            dict(
                id=attempt_id,
                anchor=anchor.to_dict(),
                epoch=self.regime_epoch,
                round=self.round_counter,
                **evidence,
            )
        )
        del self._anchors[:-64]

    def fit_pending(self, oracle_for, deadline):
        groups = {}
        for row in self._anchors:
            if "deployment" in row:
                dep = DeploymentSpec.from_dict(row["deployment"])
                groups.setdefault(dep, []).append(row)
        if not groups:
            return False
        # A timeout must leave the entire batch available for the next prediction.
        priced = []
        for dep, rows in groups.items():
            steps = [AnchorSample.from_dict(row["anchor"]).step for row in rows]
            oracle = oracle_for(dep, steps)
            for row, step in zip(rows, steps, strict=True):
                if monotonic() >= deadline:
                    raise TimeoutError
                priced.append((row, _components(oracle, step)))
        if monotonic() >= deadline:
            raise TimeoutError
        for row, cost in priced:
            row["components"] = cost
            del row["deployment"]
        self._fit(oracle)
        if not self.regime_epoch and not self.round_counter:
            self.baseline_calibration = self.live_calibration
        return True

    def _fit(self, oracle, auto_eager_floor=True):
        lineage = set()
        head = self.lineage_head_id
        while head and head not in lineage:
            lineage.add(head)
            head = self._parents.get(head)
        weighted = []
        components = []
        for row in self._anchors:
            a = AnchorSample.from_dict(row["anchor"])
            w = self.options["recency_decay"] ** (self.round_counter - row["round"])
            w *= self.options["epoch_decay"] ** (self.regime_epoch - row["epoch"])
            if row["id"] not in lineage:
                w *= self.options["lineage_decay"]
            if w > 0:
                weighted.append(replace(a, weight=a.weight * w))
                components.append(row["components"])
        self.live_calibration = reanchor_calibration(
            oracle,
            weighted,
            components=components,
            prior_profile=self.live_calibration,
            auto_eager_floor=auto_eager_floor,
        )

    def calibrate_baseline(
        self, oracle, anchors, *, baseline_attempt_id, kineto_hotspots=None, auto_eager_floor=True
    ):
        self.lineage_head_id = baseline_attempt_id
        self._anchor(
            oracle,
            baseline_attempt_id,
            anchors,
            kineto_hotspots,
            promoted=True,
            auto_eager_floor=auto_eager_floor,
        )
        self.baseline_calibration = self.live_calibration
        return self.live_calibration

    def promote_parent(
        self, new_head_id, *, measured_anchors=None, kineto_hotspots=None, base_oracle=None
    ):
        if new_head_id == self.lineage_head_id:
            return self.live_calibration
        self._parents.setdefault(new_head_id, self.lineage_head_id)
        self.lineage_head_id = new_head_id
        self.regime_epoch += 1
        self.aci_quantile = max(self.noise, self.aci_quantile)
        if self.rls is not None:
            self.rls.inflate_on_regime_shift()
        self._anchor(base_oracle, new_head_id, measured_anchors, kineto_hotspots, promoted=True)
        return self.live_calibration

    def _compare_predictions(self, rows):
        if len(rows) < 3:
            return False, False
        actual = [r["actual_relative_change"] for r in rows]

        def score(key):
            preds = [r[key] for r in rows]
            false_regressions = sum(
                p > self.noise and a < -self.noise for p, a in zip(preds, actual)
            )
            return (
                mean(abs(p - a) for p, a in zip(preds, actual)),
                false_regressions,
                spearman_rho(preds, actual) or 0.0,
            )

        prior, fp, rho = score("phys_relative_change")
        learned, learned_fp, learned_rho = score("rls_relative_change")
        return learned < prior, learned_fp <= fp and learned_rho >= rho

    def _correct_cost(self, features, prior, rows):
        """Estimate shared log-cost slopes and drift against the current reference."""
        if not rows or not any(features):
            return prior
        n = len(features) + 1
        gram = [[0.0] * n for _ in range(n)]
        rhs = [0.0] * n
        mass = 0.0
        limit = 0.0
        for row in rows:
            same_parent = row["parent_id"] == self.lineage_head_id
            x = (*row["cost_features"], float(same_parent))
            error = math.log1p(row["actual_relative_change"]) - math.log1p(
                row["phys_relative_change"]
            )
            weight = self.options["recency_decay"] ** (self.round_counter - row["round"])
            mass += weight
            limit = max(limit, abs(error))
            for i, a in enumerate(x):
                rhs[i] += weight * a * error
                for j, b in enumerate(x):
                    gram[i][j] += weight * a * b
        if not mass:
            return prior
        # Penalize a one-RMS change equally across dimensions, with a noise floor.
        for i in range(n):
            gram[i][i] += max(self.noise**2, gram[i][i] / mass)
        coef = _solve_linear_system(gram, rhs)
        if not coef:
            return prior
        shift = sum(a * b for a, b in zip(coef, (*features, 1.0), strict=True))
        return math.expm1(math.log1p(prior) + max(-limit, min(limit, shift)))

    def predict(
        self,
        *,
        phys_delta,
        track,
        parent_ms=None,
        exec_mode="mixed",
        layer_edits=None,
        num_layers=1,
        has_tier_a_cliff=False,
        attempt_id=None,
        cost_features=(),
    ):
        if self.rls is None:
            rls, sigma, count = phys_delta, 0.0, 0
            cost_features = ()
        else:
            exposure = self.rls.build_exposure_vector(
                layer_edits=layer_edits, num_layers=num_layers
            )
            rls, sigma, count = self.rls.predict(
                exec_mode=exec_mode, phys_delta=phys_delta, parent_ms=parent_ms, exposure=exposure
            )
        history = self._observations.values()
        use_rls, safe_direction = False, True
        rows = []
        if track == "graph" and count:
            edits = [
                r
                for r in history
                if r["mode"] == exec_mode and r["track"] == "graph" and r["eligible"]
            ]
            use_rls = all(self._compare_predictions(edits[-24:]))
        elif any(cost_features) and not has_tier_a_cliff and phys_delta > -1:
            rows = [
                r
                for r in history
                if r.get("cost_features")
                and r["eligible"]
                and len(r["cost_features"]) == len(cost_features)
            ][-24:]
            rls = self._correct_cost(cost_features, phys_delta, rows)
            use_rls, safe_direction = self._compare_predictions(rows)
        # An extrapolated saving cannot consume the entire parent step.
        if use_rls and rls < -0.95:
            use_rls = False
            sigma = max(sigma, abs(rls - phys_delta))
        pred = rls if use_rls else phys_delta
        cal = self.live_calibration
        error = cal.loo_mape if cal.loo_mape is not None else cal.fit_mape
        if len(rows) >= 3:
            # Paired changes share most errors of the absolute step calibration.
            key = "rls_relative_change" if use_rls else "phys_relative_change"
            error = math.sqrt(mean((r[key] - r["actual_relative_change"]) ** 2 for r in rows))
        uncertainty = max(0.12 if error is None else error, sigma)
        width = self.options["lcb_z"] * uncertainty + self.aci_quantile
        advice = "unknown"
        if has_tier_a_cliff or pred - width > self.noise:
            advice = "regression"
        elif pred + width < -self.noise:
            advice = "improvement"
        # Better magnitude estimates alone cannot authorize a directional decision.
        if use_rls and not safe_direction and not has_tier_a_cliff:
            advice = "unknown"
        return AdaptivePrediction(
            pred,
            phys_delta,
            rls,
            uncertainty,
            pred - width,
            pred + width,
            self.aci_quantile,
            ("physics_residual" if cost_features else "physics_rls")
            if use_rls
            else "physics_prior",
            advice,
            cost_features,
        )

    def observe(
        self,
        *,
        attempt_id,
        parent_id,
        track,
        phys_delta,
        actual_delta,
        parent_ms=None,
        exec_mode="mixed",
        layer_edits=None,
        num_layers=1,
        fidelity="s4",
        promoted=False,
        measured_anchors=None,
        kineto_hotspots=None,
        base_oracle=None,
        snapshot=None,
        preview=None,
        is_cliff=False,
    ):
        if attempt_id in self._observations:
            return self._observations[attempt_id]
        if not is_finite_number(actual_delta) or not is_finite_number(phys_delta):
            raise ValueError("Invalid GPU measurement")
        if snapshot is None:
            snapshot = self.predict(
                phys_delta=phys_delta,
                track=track,
                parent_ms=parent_ms,
                exec_mode=exec_mode,
                layer_edits=layer_edits,
                num_layers=num_layers,
                has_tier_a_cliff=is_cliff,
            ).to_dict()
        # Retain S3 for paired diagnostics. Never train or score twice on the same edit.
        if fidelity == "s3":
            self._previews.setdefault(attempt_id, (actual_delta, snapshot))
            return None
        if fidelity != "s4":
            raise ValueError("Unknown GPU measurement fidelity")
        if attempt_id in self._previews:
            preview, snapshot = self._previews.pop(attempt_id)
        pred = snapshot["relative_change"]
        error = abs(pred - actual_delta)
        issued = snapshot["active_expert"]
        # A pending forecast from an older learner can be scored but cannot calibrate physics.
        if self.rls is not None or issued == "physics_prior":
            self.active_expert = issued
            width = snapshot["uncertainty"] * self.options["lcb_z"] + snapshot["aci_quantile"]
            step = self.options["aci_step"] * (int(error > width) - self.options["aci_alpha"])
            self.aci_quantile = max(0.0, min(1.0, self.aci_quantile + step))

        self._parents[attempt_id] = parent_id
        features, updated = (), False
        if self.rls is not None and not is_cliff:
            if track == "graph" and layer_edits:
                exposure = self.rls.build_exposure_vector(
                    layer_edits=layer_edits, num_layers=num_layers
                )
                updated = self.rls.update(
                    exec_mode=exec_mode,
                    actual_delta=actual_delta,
                    parent_ms=parent_ms,
                    exposure=exposure,
                )
            elif track in ("config", "scheduler"):
                features = snapshot.get("cost_features") or ()
                updated = (
                    any(features)
                    and min(phys_delta, actual_delta) > -1
                    and all(map(is_finite_number, features))
                )
        self.round_counter += 1
        row = dict(
            attempt_id=attempt_id,
            parent_id=parent_id,
            fidelity=fidelity,
            mode=exec_mode,
            track=track,
            actual_relative_change=actual_delta,
            s3_relative_change=preview,
            pre_relative_change=pred,
            phys_relative_change=phys_delta,
            rls_relative_change=snapshot["rls_relative_change"],
            eligible=updated,
            cost_features=features,
            round=self.round_counter,
            abs_error=error,
            prior_abs_error=abs(phys_delta - actual_delta),
            pre_active_expert=issued,
        )
        self._observations[attempt_id] = row
        if promoted:
            self.promote_parent(
                attempt_id,
                measured_anchors=measured_anchors,
                kineto_hotspots=kineto_hotspots,
                base_oracle=base_oracle,
            )
        else:
            self._anchor(base_oracle, attempt_id, measured_anchors, kineto_hotspots)
        return row

    def progress_summary(self):
        rows = list(self._observations.values())

        def metrics(part):
            if not part:
                return {"count": 0}
            return dict(
                count=len(part),
                mae=mean(r["abs_error"] for r in part),
                prior_mae=mean(r["prior_abs_error"] for r in part),
                spearman_rho=spearman_rho(
                    [r["pre_relative_change"] for r in part],
                    [r["actual_relative_change"] for r in part],
                ),
            )

        mid = (len(rows) + 1) // 2
        return dict(
            observed_rounds=self.round_counter,
            regime_epoch=self.regime_epoch,
            active_expert=self.active_expert,
            aci_quantile=self.aci_quantile,
            learned_edit_costs_us=self.rls.learned_costs_us() if self.rls is not None else {},
            early_half=metrics(rows[:mid]),
            late_half=metrics(rows[mid:]),
        )

    def to_dict(self):
        return dict(
            schema_version=ADAPTIVE_SCHEMA_VERSION,
            options=self.options,
            live_calibration=self.live_calibration.to_dict(),
            baseline_calibration=self.baseline_calibration.to_dict(),
            modes=self.rls._modes if self.rls is not None else None,
            anchors=self._anchors,
            parents=self._parents,
            observations=list(self._observations.values()),
            previews=self._previews,
            regime_epoch=self.regime_epoch,
            lineage_head_id=self.lineage_head_id,
            active_expert=self.active_expert,
            aci_quantile=self.aci_quantile,
            last_settlement=self.last_settlement,
            des_state=self.des_state,
        )

    @classmethod
    def from_dict(cls, data, *, learn_residuals=True):
        if data["schema_version"] not in (2, ADAPTIVE_SCHEMA_VERSION):
            raise ValueError("Incompatible GPU S1 state")
        engine = cls(
            **data["options"], learn_residuals=learn_residuals and data["modes"] is not None
        )
        engine.des_state = data.get("des_state", {})
        engine.live_calibration = CalibrationProfile.from_dict(data["live_calibration"])
        engine.baseline_calibration = CalibrationProfile.from_dict(data["baseline_calibration"])
        if engine.rls is not None:
            engine.rls._modes = data["modes"]
            engine.active_expert = data["active_expert"]
        # Older checkpoints retain their fit, but their raw deployment cannot be reconstructed.
        engine._anchors = [
            row for row in data["anchors"] if "components" in row or "deployment" in row
        ]
        engine._parents = data["parents"]
        engine._observations = {r["attempt_id"]: r for r in data["observations"]}
        engine._previews = data["previews"]
        engine.round_counter = len(engine._observations)
        for key in (
            "regime_epoch",
            "lineage_head_id",
            "aci_quantile",
            "last_settlement",
        ):
            setattr(engine, key, data[key])
        return engine

    def save(self, path):
        atomic_write_json(Path(path), self.to_dict())

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(read_regular(Path(path), 16 << 20)))
