"""Expand hardware presets before sending test steps to Buildkite."""

import argparse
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="?", default="nightly", choices=("nightly", "direct-codex"))
    args = parser.parse_args()
    pipeline = yaml.safe_load(
        (PIPELINE_DIR / f"test-{args.suite}.yml").read_text(encoding="utf-8"),
    )
    presets_path = PIPELINE_DIR / "common" / "ci_mirror_hardwares.yml"
    presets = yaml.safe_load(presets_path.read_text(encoding="utf-8"))
    expand(pipeline["steps"], presets)
    print(yaml.safe_dump(pipeline, sort_keys=False, allow_unicode=True), end="")
