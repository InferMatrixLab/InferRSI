"""RSIBench-Infra Lite task contracts and offline Harbor trial evidence."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import yaml

SUITE = "rsibench-infra"
# Public source contract: GenSI-THUAIR/RSIBench-Infra, including its verifier schema.
REVISION = "bb77cf14c9b1e122db8c28256936fdf8ba0f7d2f"
PRESET = "configs/harbor-modal.yaml"
TASKS = {
    "infer-llada2p1mini-16b": "sglang",
    "infer-museglimmer-30b": "vllm",
    "infer-qwen3p8-27b": "sglang",
    "infer-qwen3vl-32b": "sglang",
    "infer-wan2p2ti2v-5b": "vllm-omni",
}
_RESOURCE_KEYS = ("nodes", "gpus", "gpu_types", "cpus", "memory_mb", "storage_mb")


def _resources(env: dict) -> dict:
    return {key: env[key] for key in _RESOURCE_KEYS if key in env}


def list_tasks(root: Path) -> list[dict]:
    """Mirror the separate-mode allocations in upstream schemas/run_config.py."""
    try:
        config = yaml.safe_load((root / PRESET).read_bytes())
        overrides = config["runtime"]["resources"]
        expected = sorted(TASKS)
        tasks = root / "tasks"
        if sorted(entry["path"] for entry in config["tasks"]) != [
            f"tasks/{name}" for name in expected
        ] or sorted(item.name for item in tasks.iterdir()) != expected:
            raise ValueError
        result = []
        for name in expected:
            task = yaml.safe_load((tasks / name / "task.yaml").read_bytes())
            engine = Path(task["verifier"]["scoring"]["engine_repo"]).name
            if (
                task["schema_version"] != "1.4"
                or task["task"]["name"] != f"rsibench/{name}"
                or engine != TASKS[name]
            ):
                raise ValueError
            agent = _resources(task["environment"])
            benchmark = _resources(task["verifier"]["environment"])
            declared = {"agent": agent, "benchmark": benchmark, "serve": agent}
            result.append({
                "task": name,
                "engine": engine,
                "declared_resources": declared,
                "effective_resources": {
                    role: base | _resources(overrides[role]) for role, base in declared.items()
                },
            })
        return result
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise ValueError("Invalid RSIBench-Infra Lite task set or contract") from exc


def _file(trial: Path, name: str) -> Path:
    path = trial / name
    if path.resolve() != path or not path.is_file():
        raise ValueError("Missing or misplaced trial artifact")
    return path


def _object(trial: Path, name: str) -> dict:
    data = json.loads(_file(trial, name).read_bytes())
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data


def _submission(trial: Path, directory: str) -> dict:
    name = directory + "/patch-metadata.json"
    meta = _object(trial, name)
    if meta["layer_artifact"] != "submit_oci.tar.gz":
        raise ValueError("Unexpected OCI artifact")
    layer = directory + "/submit_oci.tar.gz"
    digest = hashlib.sha256()
    with _file(trial, layer).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if meta["layer_sha256"] != "sha256:" + digest.hexdigest():
        raise ValueError("OCI layer digest mismatch")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", meta["diff_id"]):
        raise ValueError("Invalid OCI diff_id")
    return {"metadata_file": name, "layer_file": layer, "layer_sha256": meta["layer_sha256"],
            "diff_id": meta["diff_id"]}


def _number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _scores(raw: dict, mode: str) -> dict:
    # Do not fill absent fields with zero. Harbor's numeric summary loses nulls and reasons.
    fields = ("performance_score", "reward", "sol_score", "sol_score_valid", "sol_score_status",
              "deploy_success", "accuracy_within_tolerance", "rollout_gate_passed",
              "grm_succ_quality", "grm_gate_failed")
    scores = {key: raw[key] for key in fields if key in raw}
    for key in ("deploy_success", "accuracy_within_tolerance", "rollout_gate_passed",
                "grm_succ_quality", "sol_score_valid"):
        if key in raw and (not _number(raw[key]) or raw[key] not in (0, 1)):
            raise ValueError("Invalid verifier flag")
    for key in ("performance_score", "reward", "sol_score"):
        if key in raw and not _number(raw[key]) and not (key == "sol_score" and raw[key] is None):
            raise ValueError("Invalid numeric score")
    if "sol_score_status" in raw and raw["sol_score_status"] not in (
        "computed", "undefined_nonpositive_or_nonfinite_denominator",
    ):
        raise ValueError("Unknown SOL status")
    if "grm_gate_failed" in raw and (
        raw["grm_gate_failed"] != "grm_transferable_infra_optimization"
        or raw.get("grm_succ_quality") == 1
    ):
        raise ValueError("Inconsistent compliance veto")
    if mode != "score":
        return dict(scores, status="ungraded", reason=mode)
    performance, reward, sol = raw["performance_score"], raw["reward"], raw["sol_score"]
    if sol is None:
        if (raw["sol_score_valid"] != 0 or reward == 0
                or raw["sol_score_status"] != "undefined_nonpositive_or_nonfinite_denominator"):
            raise ValueError("Inconsistent undefined SOL score")
    elif (raw["sol_score_valid"] != 1 or raw["sol_score_status"] != "computed"
          or (sol == 0) != (reward == 0)):
        raise ValueError("Inconsistent numeric SOL score")

    # An unavailable judge can leave a positive reward in the upstream file.
    veto = "grm_gate_failed" in raw or raw.get("grm_succ_quality") == 0
    accuracy = raw.get("accuracy_within_tolerance")
    rollout = raw.get("rollout_gate_passed", 1)
    if raw["deploy_success"] == 0:
        if performance != 0 or reward != 0:
            raise ValueError("Inconsistent deployment failure")
        reason = "deployment_failed"
    elif accuracy is None or reward != (0 if veto or not accuracy or not rollout else performance):
        raise ValueError("Inconsistent gate result")
    elif veto:
        reason = "compliance_failed"
    elif not accuracy:
        reason = "accuracy_failed"
    else:
        reason = "scored" if rollout else "rollout_failed"
    if "grm_error" in raw or (not veto and "grm_succ_quality" not in raw):
        return dict(scores, status="ungraded", reason="compliance_unavailable")
    return dict(scores, status="graded", reason=reason)


def read_result(trial: Path, task: str, *, upstream_revision: str, returncode: int = 0) -> dict:
    """Read one retained source-run trial. No offline import grants a formal verdict."""
    trial = trial.resolve()
    record = {"suite": SUITE, "task": task, "upstream_revision": upstream_revision,
              "formal": False, "status": "invalid_result"}
    if returncode != 0:
        return dict(record, status="runner_failed", returncode=returncode)
    if upstream_revision != REVISION or task not in TASKS:
        return dict(record, reason="unexpected_source")
    # Harbor relocates the verifier logs and artifacts together for the optimize step.
    prefix = "steps/optimize/" if (trial / "steps/optimize").exists() else ""
    verifier = prefix + "verifier/"
    if (trial / (verifier + "infrastructure-error.json")).exists():
        return dict(record, status="runner_failed", reason="infrastructure_error")
    try:
        if (trial / "result.json").exists():
            result = _object(trial, "result.json")
            if result.get("exception_info") is not None:
                return dict(record, status="runner_failed", reason="trial_exception")
            if result["task_name"] not in (task, f"rsibench/{task}"):
                return dict(record, reason="wrong_trial")
        config = _object(trial, "config.json")
        if Path(config["task"]["path"]).name != task:
            return dict(record, reason="wrong_task")
        mode = config["verifier"]["kwargs"]["mode"]
        if mode not in ("score", "smoke", "calibrate"):
            return dict(record, reason="unknown_mode")
        record.update(mode=mode, config_file="config.json", reward_file=verifier + "reward.json")
        raw = _object(trial, record["reward_file"])
        record.update(_submission(trial, prefix + "artifacts"))
        record.update(_scores(raw, mode))
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        record["reason"] = "missing_or_invalid_trial_evidence"
    return record
