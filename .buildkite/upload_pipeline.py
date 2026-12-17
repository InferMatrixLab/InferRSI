"""Expand hardware presets before sending test steps to Buildkite."""

import os
import re
from copy import deepcopy
from pathlib import Path

import yaml

PIPELINE_DIR = Path(__file__).resolve().parent


def _secret_mapping(secrets):
    return secrets if isinstance(secrets, dict) else {key: key for key in secrets}


def expand(steps, presets):
    for step in steps:
        hardware = step.pop("mirror_hardwares", None)
        if hardware is not None:
            preset = presets[hardware].copy()
            suffix = step.get("env", {}).get("INFERRSI_E2E_IMAGE_SUFFIX")
            if suffix:
                if not re.fullmatch(r"-[a-z0-9][a-z0-9._-]{0,90}", suffix):
                    raise ValueError("Invalid image suffix")
                preset["plugins"] = deepcopy(preset["plugins"])
                for plugin in preset["plugins"]:
                    for name, config in plugin.items():
                        if name.startswith("docker#"):
                            config["image"] += suffix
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


def pipeline_for(environment):
    config = yaml.safe_load((PIPELINE_DIR / "test-nightly.yml").read_text(encoding="utf-8"))
    steps = config["steps"]
    # Buildkite interpolates required image variables before evaluating step conditions.
    if environment.get("QWEN4_TTFT") != "1":
        for group in steps:
            if "steps" in group:
                group["steps"] = [
                    job for job in group["steps"] if job.get("key") != "qwen4-35b-ttft-a2"
                ]
    presets_path = PIPELINE_DIR / "common" / "ci_mirror_hardwares.yml"
    presets = yaml.safe_load(presets_path.read_text(encoding="utf-8"))
    expand(steps, presets)
    return {"steps": steps}


if __name__ == "__main__":
    pipeline = pipeline_for(os.environ)
    print(yaml.safe_dump(pipeline, sort_keys=False, allow_unicode=True), end="")
