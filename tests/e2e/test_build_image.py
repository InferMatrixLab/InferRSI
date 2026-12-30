"""Exercise the Nightly build commands without Docker or registry access."""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(os.name != "posix", reason="Buildkite CPU jobs use Bash")
@pytest.mark.parametrize("suffix", ["", "-rsi-test", "-qwen4-ttft", "-hunyuan"])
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
    caches = [f"{cache}-base", cache] if suffix in ("-rsi-test", "-qwen4-ttft") else [cache]
    assert len(builds) == len(caches)
    for build, tag in zip(builds, caches):
        assert f"--cache-from type=registry,ref={tag} " in build
        assert "BUILDKIT_INLINE_CACHE=1" in build and f"--tag {tag} " in build
        assert f"push {tag}" in lines
        assert "--secret " in build and "packages.example.com" not in build
    image = f"{repository}:example-build{suffix}"
    assert f"--tag {image} " in builds[-1] and f"push {image}" in lines
    if suffix == "-hunyuan":
        assert f"--build-arg OMNI_IMAGE={repository}:example-build " in builds[0]
        assert "--file tests/e2e/hunyuan/Dockerfile " in builds[0]
        assert "hunyuan_inputs.py" not in (ROOT / "tests/e2e/Dockerfile").read_text()
        assert "hunyuan_inputs.py" in (ROOT / "tests/e2e/hunyuan/Dockerfile").read_text()
    elif suffix:
        local = builds[0].split("--tag ")[1].split()[0]
        assert "example-build" in local and f"IMAGE={local} " in builds[1]
        assert f"image rm --no-prune {local}" in lines
    if suffix == "-qwen4-ttft":
        assert f"meta-data set qwen4-ttft-image-digest sha256:{'b' * 64}" in lines


@pytest.mark.skipif(os.name != "posix", reason="Buildkite CPU jobs use Bash")
def test_omni_cache_tracks_main_without_using_stale_commits(tmp_path):
    upstream = tmp_path / "upstream"
    cache = tmp_path / "cache"
    cache.mkdir()
    script = ROOT / "tests/e2e/fetch-omni-main.sh"

    def git(path, *args):
        return subprocess.check_output(["git", "-C", path, *args], text=True).strip()

    def fetch(name, revision, source=upstream, *, check=True):
        path = tmp_path / name
        path.mkdir()
        git(path, "init", "-q")
        git(path, "remote", "add", "origin", source.as_uri())
        result = subprocess.run(
            ["sh", script, path, revision, cache], check=check, capture_output=True, text=True,
            env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}",
                 "GIT_TRACE_PACKFILE": str(path / "transfer")},
        )
        if check:
            assert git(path, "rev-parse", "origin/main") == revision
            git(path, "checkout", "--detach", revision)
            assert git(path, "rev-parse", "HEAD") == revision
            assert git(path, "remote", "get-url", "origin") == source.as_uri()
        return result

    upstream.mkdir()
    git(upstream, "init", "-q", "-b", "main")
    git(upstream, "config", "user.name", "Test")
    git(upstream, "config", "user.email", "test@example.invalid")
    (upstream / "shared").write_bytes(os.urandom(65536))
    git(upstream, "add", "shared")
    git(upstream, "commit", "-qm", "first")
    first = git(upstream, "rev-parse", "HEAD")
    fetch("cold", first)
    offline = tmp_path / "offline"
    fetch("same", first, offline)
    git(upstream, "commit", "--allow-empty", "-qm", "second")
    second = git(upstream, "rev-parse", "HEAD")
    sleep = tmp_path / "sleep"
    sleep.write_text("#!/bin/sh\nexit 0\n")
    sleep.chmod(0o755)
    assert fetch("stale", second, offline, check=False).returncode != 0
    assert first in fetch("advanced", second).stdout
    cold_size = (tmp_path / "cold/transfer").stat().st_size
    assert (tmp_path / "advanced/transfer").stat().st_size < cold_size
    (cache / "tip").write_text(first)
    fetch("interrupted", second)
    (cache / "main.pack").write_bytes(b"broken")
    fetch("recovered", second)
    assert git(tmp_path / "advanced", "fsck", "--connectivity-only", "--no-dangling") == ""


@pytest.mark.skipif(os.name != "posix", reason="Buildkite CPU jobs use Bash")
@pytest.mark.parametrize("mirror", [True, False], ids=["second-mirror", "origin-fallback"])
def test_turbo_snapshot_is_reusable_offline(tmp_path, mirror):
    script = ROOT / "tests/e2e/fetch-omni-main.sh"
    url = "https://github.com/Bounty-hunter/vllm-omni"
    repo = tmp_path / "repo"
    cache = tmp_path / "cache"
    cache.mkdir()
    subprocess.run(["git", "init", "-q", repo], check=True)
    entry = "tests/e2e/accuracy/qwen_image_21/run_accuracy.py"
    (repo / entry).parent.mkdir(parents=True)
    (repo / entry).write_text("# fixture")
    subprocess.run(["git", "add", "tests"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "commit", "-qm", "suite"], cwd=repo, check=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    # Route only the selected transport to a local repository. Never contact a real proxy.
    route = "https://gh-proxy.org/" + url if mirror else url
    env = {**os.environ, "GIT_ALLOW_PROTOCOL": "file", "GIT_CONFIG_COUNT": "1",
           "GIT_CONFIG_KEY_0": f"url.{repo.as_uri()}.insteadOf", "GIT_CONFIG_VALUE_0": route}
    for name in ("cold", "offline"):
        checkout = tmp_path / name
        subprocess.run(["git", "init", "-q", checkout], check=True)
        subprocess.run(["git", "remote", "add", "origin", url], cwd=checkout, check=True)
        result = subprocess.run(["sh", script, checkout, sha, cache], env=env, check=True,
                                text=True, capture_output=True)
        if name == "cold":
            assert "Fetching Omni snapshot" in result.stdout
            assert ("falling back to origin" in result.stderr) == (not mirror)
            repo.rename(tmp_path / "unavailable")
        else:
            assert "Using cached Omni objects" in result.stdout
            assert "Fetching Omni snapshot" not in result.stdout
        content = subprocess.check_output(["git", "show", f"{sha}:{entry}"], cwd=checkout)
        assert content == b"# fixture"
