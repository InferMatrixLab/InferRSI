"""Exercise the Nightly build commands without Docker or registry access."""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(os.name != "posix", reason="Buildkite CPU jobs use Bash")
@pytest.mark.parametrize("suffix", ["", "-rsi-test", "-qwen4-ttft"])
def test_image_cache_is_separate_from_job_inputs(tmp_path, suffix):
    commands = tmp_path / "commands"
    for tool in ("docker", "buildkite-agent"):
        executable = tmp_path / tool
        executable.write_text(
            '#!/bin/sh\n'
            'echo "$*" >> "$COMMANDS"\n'
            'if [ "$1" = push ]; then echo "$2: digest: sha256:$DIGEST"; fi\n',
            encoding="utf-8",
        )
        executable.chmod(0o755)

    repository = "registry.example.com/test/ci"
    args = [f"-{suffix}"] if suffix else []
    subprocess.run(
        ["bash", ".buildkite/build_image.sh", *args], cwd=ROOT, check=True,
        env={"PATH": f"{tmp_path}:{os.environ['PATH']}", "COMMANDS": str(commands),
             "BUILDKITE_BUILD_ID": "example-build", "INFERRSI_E2E_IMAGE_REPOSITORY": repository,
             "INFERRSI_E2E_IMAGE_SUFFIX": suffix, "INFERRSI_E2E_OMNI_COMMIT": "a" * 40,
             "PIP_INDEX_URL": "https://packages.example.com/simple", "DIGEST": "b" * 64},
    )
    lines = commands.read_text(encoding="utf-8").splitlines()
    builds = [line for line in lines if line.startswith("build ")]
    cache = f"{repository}:build-cache-arm64{suffix}"
    caches = [f"{cache}-base", cache] if suffix else [cache]
    assert len(builds) == len(caches)
    for build, tag in zip(builds, caches):
        assert f"--cache-from type=registry,ref={tag} " in build
        assert "BUILDKIT_INLINE_CACHE=1" in build and f"--tag {tag} " in build
        assert f"push {tag}" in lines
        assert "--secret " in build and "packages.example.com" not in build
    image = f"{repository}:example-build{suffix}"
    assert f"--tag {image} " in builds[-1] and f"push {image}" in lines
    if suffix:
        local = builds[0].split("--tag ")[1].split()[0]
        assert "example-build" in local and f"IMAGE={local} " in builds[1]
        assert f"image rm --no-prune {local}" in lines
    if suffix == "-qwen4-ttft":
        assert f"meta-data set qwen4-ttft-image-digest sha256:{'b' * 64}" in lines
