"""Combine the physical step comparison and the pre-measurement prediction."""

from dataclasses import replace
from time import monotonic

from .contracts import S1Report
from .step_oracle import capacity_failure, compare_oracle_steps
from .worker import step_oracle
from .workload import cost_features, step_costs


class S1Estimator:
    def __init__(
        self, *, custom_hw_path=None, hf_config_path=None, backend=None, cache_path=None, model=None
    ):
        self.paths = dict(
            model=model,
            custom_hw_path=custom_hw_path,
            hf_config_path=hf_config_path,
            backend=backend,
            cache_path=cache_path,
        )

    def evaluate_round(
        self,
        *,
        parent_deployment,
        steps,
        candidate_deployment=None,
        overlay=None,
        calibration=None,
        adaptive_engine=None,
        attempt_id=None,
        noise=0.03,
        weights=None,
        workload=None,
        decode_deployment=None,
        candidate_decode=None,
        conditional_risk=False,
        deadline=None,
    ):
        cal = calibration or (adaptive_engine.live_calibration if adaptive_engine else None)
        hazard = (
            overlay
            and overlay.source == "graph_diff"
            and (overlay.cliff_reasons or conditional_risk)
        )

        def oracle(deployment, *, decode=False):
            shapes = [] if hazard else steps
            if decode_deployment:
                shapes = [step for step in shapes if (step.phase == "decode") == decode]
            return step_oracle(deployment, shapes, deadline, calibration=cal, **self.paths)

        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError
        parent = oracle(parent_deployment)
        candidate = parent
        if candidate_deployment and candidate_deployment != parent_deployment:
            candidate = oracle(candidate_deployment)
        failure = capacity_failure(parent, candidate, noise)
        if failure is not None:
            return failure
        decode_pair = None
        if decode_deployment:
            decode_pair = (
                oracle(decode_deployment, decode=True),
                oracle(candidate_decode or decode_deployment, decode=True),
            )
            failure = capacity_failure(*decode_pair, noise)
            if failure is not None:
                return failure
        # A conditional path has no measured frequency. A confirmed cliff needs no point estimate.
        if hazard:
            cliffs = overlay.cliff_reasons
            config_changed = candidate is not parent or (
                decode_pair and decode_pair[0].deployment != decode_pair[1].deployment
            )
            return S1Report(
                track="hybrid" if config_changed else "graph",
                advice="regression" if cliffs else "unknown",
                tier="tier_a_cliff" if cliffs else "tier_a_risk",
                reason=f"tier_a_cliff:{','.join(cliffs)}" if cliffs else "conditional_graph_hazard",
                noise=noise,
                calibration_status=parent.calibration.status,
            )
        report = compare_oracle_steps(
            parent,
            candidate,
            steps,
            weights=weights,
            workload=workload,
            overlay=overlay,
            noise=noise,
            decode_pair=decode_pair,
            deadline=deadline,
        )
        if not adaptive_engine or report.relative_change is None:
            return report
        rows = report.details["parent_table"]
        modes = {
            "prefill"
            if r["phase"] == "prefill"
            else ("graph_decode" if r["cuda_graph_hit"] else "eager_decode")
            if r["phase"] == "decode"
            else "mixed"
            for r in rows
        }
        mode = next(iter(modes)) if len(modes) == 1 else "mixed"
        edits = overlay.measured_edits() if overlay and report.track == "graph" else {}
        features = ()
        if adaptive_engine.rls is not None and report.track == "config" and not decode_pair:
            features = cost_features(
                step_costs(parent.deployment, rows, report.parent_ms),
                step_costs(
                    candidate.deployment, report.details["candidate_table"], report.candidate_ms
                ),
            )
        ap = adaptive_engine.predict(
            track=report.track,
            parent_ms=report.parent_ms,
            phys_delta=report.relative_change,
            exec_mode=mode,
            layer_edits=edits,
            cost_features=features,
            num_layers=parent.model.num_hidden_layers,
            attempt_id=attempt_id,
            has_tier_a_cliff=report.tier == "tier_a_cliff",
        )
        details = dict(report.details, adaptive=ap.to_dict(), exec_mode=mode, layer_edits=edits)
        if features:
            within_noise = abs(ap.relative_change) <= noise
            report = replace(
                report,
                reason="within_noise_band" if within_noise else "ok",
                tier="unclassified" if within_noise else "tier_b_coarse",
            )
        return replace(
            report,
            advice=ap.advice,
            relative_change=ap.relative_change,
            candidate_ms=max(1e-4, report.parent_ms * (1 + ap.relative_change)),
            uncertainty=ap.uncertainty,
            details=details,
        )
