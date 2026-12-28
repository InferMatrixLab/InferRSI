"""CPU-only GPU S1 performance estimates for service campaigns."""

from .adaptive import AdaptivePrediction, AdaptiveS1Engine, OnlineMicroCostRLS
from .anchor_calibrator import extract_kineto_hotspots, fit_calibration, reanchor_calibration
from .base_model import (
    DEFAULT_BACKEND,
    OP_FAMILIES,
    BackendUnavailableError,
    StepPhysicsBackend,
    backend_available,
    create_backend,
)
from .contracts import (
    AnchorSample,
    CalibrationProfile,
    DeploymentSpec,
    HardwareSpec,
    MicroProbeGrid,
    ModelSpec,
    OpDeltaOverlay,
    PairwisePosterior,
    S1Report,
    SchedulerSpec,
    StepCost,
    StepCostRow,
    StepSpec,
)
from .des_calibrator import Observation, fit_des
from .des_simulator import DesResult, ServingDesBackend, compare_trajectory, simulate
from .graph_diff import GraphDiffReport, diff_graph_sources
from .micro_probe import collect_probe, probe_anchors
from .pipeline import S1Estimator
from .specs import HARDWARE_SPECS, MODEL_PRESETS, get_hardware_spec, get_model_spec
from .step_oracle import StepCostOracle, compare_deployments
from .surrogate import AdaptiveStepSurrogate
from .worker import parse_deployment, predict_job

__all__ = [
    "DEFAULT_BACKEND",
    "HARDWARE_SPECS",
    "MODEL_PRESETS",
    "OP_FAMILIES",
    "AdaptivePrediction",
    "AdaptiveS1Engine",
    "AdaptiveStepSurrogate",
    "AnchorSample",
    "BackendUnavailableError",
    "CalibrationProfile",
    "DeploymentSpec",
    "DesResult",
    "GraphDiffReport",
    "HardwareSpec",
    "MicroProbeGrid",
    "ModelSpec",
    "Observation",
    "OnlineMicroCostRLS",
    "OpDeltaOverlay",
    "PairwisePosterior",
    "S1Estimator",
    "S1Report",
    "SchedulerSpec",
    "ServingDesBackend",
    "StepCost",
    "StepCostOracle",
    "StepCostRow",
    "StepPhysicsBackend",
    "StepSpec",
    "backend_available",
    "collect_probe",
    "compare_deployments",
    "compare_trajectory",
    "create_backend",
    "diff_graph_sources",
    "extract_kineto_hotspots",
    "fit_calibration",
    "fit_des",
    "get_hardware_spec",
    "get_model_spec",
    "parse_deployment",
    "predict_job",
    "probe_anchors",
    "reanchor_calibration",
    "simulate",
]
