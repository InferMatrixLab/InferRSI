"""Expand hardware presets before sending test steps to Buildkite."""

import os
import re
from copy import deepcopy
from pathlib import Path

import yaml

PIPELINE_DIR = Path(__file__).resolve().parent


def _secret_mapping(secrets):
    return secrets if isinstance(secrets, dict) else {key: key for key in secrets}


def configure_container(step, preset):
    containers = [config for plugin in preset["plugins"] for name, config in plugin.items()
                  if name.startswith("docker#")]
    if not containers:
        return
    docker, = containers
    sandbox_security = preset.pop("sandbox_security", None)
    if step.pop("agent_sandbox", False):
        docker["security-opts"] = sandbox_security
    # Keep the suffix on the host for image selection and post-command cleanup.
    env = step.get("env", {}).copy()
    suffix = env.pop("INFERRSI_E2E_IMAGE_SUFFIX", "")
    image_from = step.pop("image_from", None)
    if image_from:
        if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", image_from):
            raise ValueError("Invalid image variable")
        docker["image"] = "$${" + image_from + "}"
        docker["expand-image-vars"] = True
        docker["environment"].append(image_from)
    else:
        if suffix and not re.fullmatch(r"-[a-z0-9][a-z0-9._-]{0,90}", suffix):
            raise ValueError("Invalid image suffix")
        docker["image"] += suffix
    # Forward only job secrets. Registry credentials stay on the host.
    forwarded = [*step.get("secrets", []), *env, *step.pop("pass_env", [])]
    forwarded = [key for key in forwarded if key not in preset.get("secrets", [])]
    docker["environment"] = list(dict.fromkeys([*docker["environment"], *forwarded]))


def expand(steps, presets):
    for step in steps:
        hardware = step.pop("mirror_hardwares", None)
        if hardware is not None:
            preset = deepcopy(presets[hardware])
            configure_container(step, preset)
            if "secrets" in preset or "secrets" in step:
                step["secrets"] = {
                    **_secret_mapping(preset.pop("secrets", [])),
                    **_secret_mapping(step.get("secrets", [])),
                }
            conflicts = step.keys() & preset.keys()
            if conflicts:
                raise ValueError(f"Duplicate step settings for {hardware}: {sorted(conflicts)}")
            step.update(preset)
        if "steps" in step:
            expand(step["steps"], presets)


def benchmark_jobs(group, environment, presets):
    profiles = group.pop("benchmark_tasks")
    template = group.pop("benchmark_job")
    weak = group.pop("weak_model")
    selected = environment.get("BENCHMARK_TASKS", " ".join(profiles))
    selected = selected.replace(",", " ").split()
    for task in dict.fromkeys(selected):
        if task not in profiles:
            raise ValueError(f"Unknown benchmark profile {task}. Choose from {sorted(profiles)}")
        profile = profiles[task]
        build = profile["build"]
        expand([build], presets)
        yield build
        for mode in ("rsi", "direct"):
            for tier in ("strong", "weak"):
                job = deepcopy(template)
                job.update(key=f"{task}-{mode}-{tier}", label=f"{task} · {mode} · {tier}",
                           mirror_hardwares=profile["mirror_hardwares"])
                for field in ("image_from", "pass_env"):
                    if field in profile:
                        job[field] = profile[field]
                job["secrets"].extend(profile.get("secrets", []))
                job["env"] = {"BENCHMARK_TASK": task, "BENCHMARK_MODE": mode}
                if tier == "weak":
                    job["env"]["INFERRSI_CODEX_MODEL"] = weak
                job["depends_on"] = build["key"]
                job["env"]["INFERRSI_E2E_IMAGE_SUFFIX"] = build["env"]["INFERRSI_E2E_IMAGE_SUFFIX"]
                expand([job], presets)
                yield job


def pipeline_for(environment):
    config = yaml.safe_load((PIPELINE_DIR / "test-nightly.yml").read_text(encoding="utf-8"))
    steps = config["steps"]
    presets_path = PIPELINE_DIR / "common" / "ci_mirror_hardwares.yml"
    presets = yaml.safe_load(presets_path.read_text(encoding="utf-8"))
    # Temporary manual reproduction. Never expand optimization or publishing jobs here.
    mode = environment.get("HUNYUAN_NATIVE_PROFILE", "")
    if mode not in ("", "0", "1", "smoke"):
        raise ValueError("HUNYUAN_NATIVE_PROFILE must be 0, smoke or 1")
    if mode in ("1", "smoke"):
        build = next(step for group in steps for step in group.get("steps", [])
                     if step.get("key") == "build-qwen-image-agent-a2")
        job = {
            "key": "hunyuan-native-profile", "mirror_hardwares": "910B2_4",
            "label": "Hunyuan native profiler comparison",
            "depends_on": build["key"], "timeout_in_minutes": 90 if mode == "smoke" else 660,
            "command": "python3 -I tests/e2e/hunyuan/native_profile.py"
                       + (" --smoke" if mode == "smoke" else ""),
            "pass_env": ["PYTORCH_NPU_ALLOC_CONF=expandable_segments:True"],
            "artifact_paths": ["buildkite-artifacts/hunyuan-native-*.json"],
        }
        expand([build, job], presets)
        return {"steps": [build, job]}
    expand(steps, presets)
    for group in steps:
        if "benchmark_tasks" in group:
            group["steps"].extend(benchmark_jobs(group, environment, presets))
    steps = [group for group in steps if group.get("steps", True)]
    return {"steps": steps}


if __name__ == "__main__":
    pipeline = pipeline_for(os.environ)
    print(yaml.safe_dump(pipeline, sort_keys=False, allow_unicode=True), end="")
